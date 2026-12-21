package controllers

import (
	"errors"
	"fmt"
	nethttp "net/http"
	"strings"
	"time"

	"github.com/goravel/framework/contracts/http"

	"github.com/gpuvm/gpuvm/panel/app/http/middleware"
	"github.com/gpuvm/gpuvm/panel/app/services"
	"github.com/gpuvm/gpuvm/panel/model"
	"github.com/gpuvm/gpuvm/panel/scheduler"
)

type APIController struct {
	store *services.Store
}

func NewAPIController() *APIController {
	return &APIController{store: services.DefaultStore()}
}

func NewAPIControllerWithStore(store *services.Store) *APIController {
	return &APIController{store: store}
}

func (c *APIController) ok(ctx http.Context, data any) http.Response {
	return ctx.Response().Json(nethttp.StatusOK, http.Json{"data": data})
}

func (c *APIController) created(ctx http.Context, data any) http.Response {
	return ctx.Response().Json(nethttp.StatusCreated, http.Json{"data": data})
}

func (c *APIController) writeError(ctx http.Context, err error) http.Response {
	var schedErr *scheduler.Error
	if errors.As(err, &schedErr) {
		return ctx.Response().Json(schedErr.Status, http.Json{
			"error": schedErr.Message,
			"code":  schedErr.Code,
		})
	}
	var opErr *services.OpError
	if errors.As(err, &opErr) {
		return ctx.Response().Json(opErr.Status, http.Json{
			"error": opErr.Message,
			"code":  opErr.Code,
		})
	}
	return ctx.Response().Json(nethttp.StatusInternalServerError, http.Json{
		"error": "internal server error",
		"code":  "internal_error",
	})
}

func (c *APIController) bindError(ctx http.Context, err error) http.Response {
	return ctx.Response().Json(nethttp.StatusUnprocessableEntity, http.Json{
		"error": fmt.Sprintf("invalid request body: %v", err),
		"code":  services.CodeInvalidInput,
	})
}

func (c *APIController) requireWrite(ctx http.Context) bool {
	session, ok := middleware.SessionFrom(ctx)
	return ok && services.CanWrite(session.Role)
}

func (c *APIController) forbidden(ctx http.Context) http.Response {
	return ctx.Response().Json(nethttp.StatusForbidden, http.Json{
		"error": "role does not allow write operations",
		"code":  "forbidden",
	})
}

func (c *APIController) notFound(ctx http.Context, message string) http.Response {
	return ctx.Response().Json(nethttp.StatusNotFound, http.Json{
		"error": message,
		"code":  services.CodeNotFound,
	})
}

// ---------- Health / state ----------

func (c *APIController) Health(ctx http.Context) http.Response {
	return c.ok(ctx, http.Json{
		"status":  "ok",
		"service": "gpuvm-panel",
		"time":    time.Now().UTC(),
	})
}

func (c *APIController) State(ctx http.Context) http.Response {
	return c.ok(ctx, c.store.State())
}

func (c *APIController) Nodes(ctx http.Context) http.Response {
	state := c.store.State()
	return c.ok(ctx, state.Nodes)
}

func (c *APIController) NodeShow(ctx http.Context) http.Response {
	id := ctx.Request().Route("id")
	state := c.store.State()
	var node *model.Node
	for i := range state.Nodes {
		if state.Nodes[i].ID == id {
			n := state.Nodes[i]
			node = &n
			break
		}
	}
	if node == nil {
		return c.notFound(ctx, fmt.Sprintf("node %q not found", id))
	}
	vms := make([]model.VM, 0)
	for _, vm := range state.VMs {
		if vm.NodeID == id {
			vms = append(vms, vm)
		}
	}
	return c.ok(ctx, http.Json{"node": node, "vms": vms})
}

type gpuListItem struct {
	model.GPU
	NodeName   string `json:"node_name"`
	NodeStatus string `json:"node_status"`
}

func (c *APIController) GPUs(ctx http.Context) http.Response {
	state := c.store.State()
	items := make([]gpuListItem, 0)
	for _, n := range state.Nodes {
		for _, g := range n.GPUs {
			items = append(items, gpuListItem{GPU: g, NodeName: n.Name, NodeStatus: n.Status})
		}
	}
	return c.ok(ctx, items)
}

func (c *APIController) VMs(ctx http.Context) http.Response {
	state := c.store.State()
	nodeID := strings.TrimSpace(ctx.Request().Query("node_id"))
	gpuID := strings.TrimSpace(ctx.Request().Query("gpu_id"))
	status := strings.TrimSpace(ctx.Request().Query("status"))
	filtered := make([]model.VM, 0, len(state.VMs))
	for _, vm := range state.VMs {
		if nodeID != "" && vm.NodeID != nodeID {
			continue
		}
		if gpuID != "" && vm.GPUID != gpuID {
			continue
		}
		if status != "" && vm.Status != status {
			continue
		}
		filtered = append(filtered, vm)
	}
	return c.ok(ctx, filtered)
}

func (c *APIController) VMShow(ctx http.Context) http.Response {
	id := ctx.Request().Route("id")
	state := c.store.State()
	var vm *model.VM
	for i := range state.VMs {
		if state.VMs[i].ID == id {
			v := state.VMs[i]
			vm = &v
			break
		}
	}
	if vm == nil {
		return c.notFound(ctx, fmt.Sprintf("VM %q not found", id))
	}
	var node *model.Node
	var gpu *model.GPU
	for i := range state.Nodes {
		if state.Nodes[i].ID == vm.NodeID {
			n := state.Nodes[i]
			node = &n
			for j := range n.GPUs {
				if n.GPUs[j].ID == vm.GPUID {
					g := n.GPUs[j]
					gpu = &g
					break
				}
			}
			break
		}
	}
	return c.ok(ctx, http.Json{"vm": vm, "node": node, "gpu": gpu})
}

func (c *APIController) Events(ctx http.Context) http.Response {
	state := c.store.State()
	return c.ok(ctx, state.Events)
}

func (c *APIController) Cluster(ctx http.Context) http.Response {
	state := c.store.State()
	return c.ok(ctx, http.Json{
		"cluster":  state.Cluster,
		"overview": state.Overview,
		"nodes":    state.Nodes,
	})
}

// ---------- VM lifecycle ----------

func (c *APIController) VMCreate(ctx http.Context) http.Response {
	if !c.requireWrite(ctx) {
		return c.forbidden(ctx)
	}
	var req model.CreateVMRequest
	if err := ctx.Request().Bind(&req); err != nil {
		return c.bindError(ctx, err)
	}
	vm, err := c.store.CreateVM(req)
	if err != nil {
		return c.writeError(ctx, err)
	}
	return c.created(ctx, vm)
}

func (c *APIController) VMUpdate(ctx http.Context) http.Response {
	if !c.requireWrite(ctx) {
		return c.forbidden(ctx)
	}
	var req model.CreateVMRequest
	if err := ctx.Request().Bind(&req); err != nil {
		return c.bindError(ctx, err)
	}
	vm, err := c.store.UpdateVM(ctx.Request().Route("id"), req)
	if err != nil {
		return c.writeError(ctx, err)
	}
	return c.ok(ctx, vm)
}

func (c *APIController) VMDelete(ctx http.Context) http.Response {
	if !c.requireWrite(ctx) {
		return c.forbidden(ctx)
	}
	if err := c.store.DeleteVM(ctx.Request().Route("id")); err != nil {
		return c.writeError(ctx, err)
	}
	return c.ok(ctx, http.Json{"deleted": true})
}

func (c *APIController) VMAction(ctx http.Context) http.Response {
	if !c.requireWrite(ctx) {
		return c.forbidden(ctx)
	}
	var req struct {
		Action string `json:"action"`
	}
	if err := ctx.Request().Bind(&req); err != nil {
		return c.bindError(ctx, err)
	}
	vm, err := c.store.ActionVM(ctx.Request().Route("id"), strings.ToLower(strings.TrimSpace(req.Action)))
	if err != nil {
		return c.writeError(ctx, err)
	}
	return c.ok(ctx, vm)
}

// ---------- Cluster / node-agent API ----------

func (c *APIController) NodeRegister(ctx http.Context) http.Response {
	var req model.RegisterNodeRequest
	if err := ctx.Request().Bind(&req); err != nil {
		return c.bindError(ctx, err)
	}
	node, err := c.store.RegisterNode(req)
	if err != nil {
		return c.writeError(ctx, err)
	}
	return c.ok(ctx, node)
}

func (c *APIController) NodeHeartbeat(ctx http.Context) http.Response {
	var hb model.HeartbeatRequest
	if err := ctx.Request().Bind(&hb); err != nil {
		if ctx.Request().Origin().ContentLength != 0 {
			return c.bindError(ctx, err)
		}
	}
	node, cmds, err := c.store.HeartbeatNodeFull(ctx.Request().Route("id"), hb)
	if err != nil {
		return c.writeError(ctx, err)
	}
	if cmds == nil {
		cmds = []model.VMCommand{}
	}
	return c.ok(ctx, model.HeartbeatResponse{Node: node, Commands: cmds})
}

func (c *APIController) NodeSimulate(ctx http.Context) http.Response {
	if !c.requireWrite(ctx) {
		return c.forbidden(ctx)
	}
	var req model.SimulateNodeRequest
	if err := ctx.Request().Bind(&req); err != nil {
		return c.bindError(ctx, err)
	}
	node, err := c.store.SimulateNode(req)
	if err != nil {
		return c.writeError(ctx, err)
	}
	return c.created(ctx, node)
}

func (c *APIController) NodeDelete(ctx http.Context) http.Response {
	if !c.requireWrite(ctx) {
		return c.forbidden(ctx)
	}
	if err := c.store.DeleteNode(ctx.Request().Route("id")); err != nil {
		return c.writeError(ctx, err)
	}
	return c.ok(ctx, http.Json{"deleted": true})
}
