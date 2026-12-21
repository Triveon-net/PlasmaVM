package controllers

import (
	nethttp "net/http"

	"github.com/goravel/framework/contracts/http"

	"github.com/gpuvm/gpuvm/panel/app/http/middleware"
	"github.com/gpuvm/gpuvm/panel/app/services"
)

type AuthController struct{}

func NewAuthController() *AuthController { return &AuthController{} }

func (c *AuthController) Login(ctx http.Context) http.Response {
	var req struct {
		Username string `json:"username"`
		Password string `json:"password"`
	}
	if err := ctx.Request().Bind(&req); err != nil {
		return ctx.Response().Json(nethttp.StatusUnprocessableEntity, http.Json{
			"error": "invalid request body",
			"code":  services.CodeInvalidInput,
		})
	}
	session, err := services.DefaultAuth().Authenticate(req.Username, req.Password)
	if err != nil {
		return ctx.Response().Json(nethttp.StatusUnauthorized, http.Json{
			"error": "invalid username or password",
			"code":  "invalid_credentials",
		})
	}
	token, err := services.DefaultAuth().IssueToken(session)
	if err != nil {
		return ctx.Response().Json(nethttp.StatusInternalServerError, http.Json{
			"error": "could not issue session",
			"code":  "internal_error",
		})
	}
	ctx.Response().Cookie(http.Cookie{
		Name:     services.SessionCookieName,
		Value:    token,
		Path:     "/",
		MaxAge:   int(services.SessionTTL.Seconds()),
		HttpOnly: true,
		SameSite: "lax",
	})
	return ctx.Response().Json(nethttp.StatusOK, http.Json{
		"data": http.Json{
			"username":   session.Username,
			"role":       session.Role,
			"expires_at": session.ExpiresAt,
		},
	})
}

func (c *AuthController) Logout(ctx http.Context) http.Response {
	ctx.Response().WithoutCookie(services.SessionCookieName)
	return ctx.Response().Json(nethttp.StatusOK, http.Json{"data": http.Json{"ok": true}})
}

func (c *AuthController) Me(ctx http.Context) http.Response {
	session, ok := middleware.SessionFrom(ctx)
	if !ok {
		return ctx.Response().Json(nethttp.StatusUnauthorized, http.Json{
			"error": "authentication required",
			"code":  "unauthorized",
		})
	}
	return ctx.Response().Json(nethttp.StatusOK, http.Json{"data": session})
}
