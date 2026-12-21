package middleware

import (
	"crypto/subtle"
	nethttp "net/http"
	"os"
	"strings"

	"github.com/goravel/framework/contracts/http"

	"github.com/gpuvm/gpuvm/panel/app/services"
)

const sessionContextKey = "gpuvm_session"

// AuthMiddleware validates the signed session cookie for panel API routes.
type AuthMiddleware struct{}

func NewAuthMiddleware() *AuthMiddleware { return &AuthMiddleware{} }

func (m *AuthMiddleware) Signature() string { return "gpuvm.auth" }

func (m *AuthMiddleware) Handle(ctx http.Context) {
	token := ctx.Request().Cookie(services.SessionCookieName)
	if token != "" {
		if session, err := services.DefaultAuth().ParseToken(token); err == nil {
			ctx.WithValue(sessionContextKey, session)
			ctx.Request().Next()
			return
		}
	}
	_ = ctx.Response().Json(nethttp.StatusUnauthorized, http.Json{
		"error": "authentication required",
		"code":  "unauthorized",
	}).Abort()
}

// SessionFrom returns the authenticated session stored by AuthMiddleware.
func SessionFrom(ctx http.Context) (services.Session, bool) {
	v := ctx.Value(sessionContextKey)
	session, ok := v.(services.Session)
	return session, ok
}

// ClusterTokenMiddleware protects node-agent registration/heartbeat endpoints.
type ClusterTokenMiddleware struct {
	token string
}

func NewClusterTokenMiddleware(token string) *ClusterTokenMiddleware {
	if strings.TrimSpace(token) == "" {
		token = strings.TrimSpace(os.Getenv("CLUSTER_TOKEN"))
	}
	if token == "" {
		token = "gpuvm-dev-token"
	}
	return &ClusterTokenMiddleware{token: token}
}

func (m *ClusterTokenMiddleware) Signature() string { return "gpuvm.cluster-token" }

func (m *ClusterTokenMiddleware) Handle(ctx http.Context) {
	provided := ctx.Request().Header("X-Cluster-Token")
	if subtle.ConstantTimeCompare([]byte(provided), []byte(m.token)) != 1 {
		_ = ctx.Response().Json(nethttp.StatusUnauthorized, http.Json{
			"error": "invalid cluster token",
			"code":  "cluster_unauthorized",
		}).Abort()
		return
	}
	ctx.Request().Next()
}
