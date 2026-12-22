package nodeagent

import (
	"crypto/subtle"
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
)

// LocalAPI exposes the node agent's low-latency VM console/metrics API to the
// coordinator. It is authenticated with the shared cluster token.
type LocalAPI struct {
	Runtime *Runtime
	Token   string
}

func (a *LocalAPI) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "service": "gpuvm-nodeagent"})
	})
	mux.HandleFunc("/api/v1/vm/snapshot", a.authorized(a.handleSnapshot))
	mux.HandleFunc("/api/v1/vm/input", a.authorized(a.handleInput))
	return mux
}

func (a *LocalAPI) authorized(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		provided := r.Header.Get("X-Cluster-Token")
		if subtle.ConstantTimeCompare([]byte(provided), []byte(a.Token)) != 1 {
			writeJSON(w, http.StatusUnauthorized, map[string]any{
				"error": "invalid cluster token",
				"code":  "cluster_unauthorized",
			})
			return
		}
		next(w, r)
	}
}

func (a *LocalAPI) handleSnapshot(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	id := strings.TrimSpace(r.URL.Query().Get("id"))
	offset, _ := strconv.ParseUint(r.URL.Query().Get("offset"), 10, 64)
	snap, ok := a.Runtime.Snapshot(id, offset)
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]any{
			"error": "VM not managed on this node",
			"code":  "not_found",
		})
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (a *LocalAPI) handleInput(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	var req struct {
		VMID string `json:"vm_id"`
		Data string `json:"data"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		writeJSON(w, http.StatusUnprocessableEntity, map[string]any{"error": "invalid request body"})
		return
	}
	if strings.TrimSpace(req.VMID) == "" {
		writeJSON(w, http.StatusUnprocessableEntity, map[string]any{"error": "vm_id required"})
		return
	}
	if err := a.Runtime.WriteConsole(req.VMID, req.Data); err != nil {
		writeJSON(w, http.StatusConflict, map[string]any{
			"error": err.Error(),
			"code":  "not_running",
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
