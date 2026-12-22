package routes

import (
	"github.com/goravel/framework/contracts/http"
	"github.com/goravel/framework/contracts/route"

	"github.com/gpuvm/gpuvm/panel/app/facades"
	"github.com/gpuvm/gpuvm/panel/app/http/controllers"
	"github.com/gpuvm/gpuvm/panel/app/http/middleware"
)

func Web() {
	// Dark-mode single-page panel (vanilla HTML/CSS/JS).
	facades.Route().Get("/", func(ctx http.Context) http.Response {
		return ctx.Response().File("./public/index.html")
	})
	facades.Route().Static("assets", "./public/assets")
	facades.Route().StaticFile("/favicon.svg", "./public/favicon.svg")

	authController := controllers.NewAuthController()
	apiController := controllers.NewAPIController()
	authMiddleware := middleware.NewAuthMiddleware()
	clusterTokenMiddleware := middleware.NewClusterTokenMiddleware("")

	facades.Route().Prefix("api").Group(func(r route.Router) {
		// Public / auth routes.
		r.Post("/login", authController.Login)
		r.Post("/logout", authController.Logout)
		r.Get("/health", apiController.Health)

		// Node-agent cluster API (authenticated with X-Cluster-Token).
		r.Middleware(clusterTokenMiddleware).Group(func(cr route.Router) {
			cr.Post("/nodes/register", apiController.NodeRegister)
			cr.Post("/nodes/{id}/heartbeat", apiController.NodeHeartbeat)
		})

		// Panel API (authenticated with signed session cookie).
		r.Middleware(authMiddleware).Group(func(pr route.Router) {
			pr.Get("/me", authController.Me)
			pr.Get("/state", apiController.State)
			pr.Get("/cluster", apiController.Cluster)
			pr.Get("/events", apiController.Events)

			pr.Get("/nodes", apiController.Nodes)
			pr.Get("/nodes/{id}", apiController.NodeShow)
			pr.Post("/nodes/simulate", apiController.NodeSimulate)
			pr.Delete("/nodes/{id}", apiController.NodeDelete)

			pr.Get("/gpus", apiController.GPUs)

			pr.Get("/vms", apiController.VMs)
			pr.Get("/vms/{id}", apiController.VMShow)
			pr.Post("/vms", apiController.VMCreate)
			pr.Put("/vms/{id}", apiController.VMUpdate)
			pr.Delete("/vms/{id}", apiController.VMDelete)
			pr.Post("/vms/{id}/action", apiController.VMAction)
			// Live WebSocket: VM metrics + serial console (including keyboard input).
			pr.Get("/vms/{id}/ws", apiController.VMConsoleWS)
		})
	})
}
