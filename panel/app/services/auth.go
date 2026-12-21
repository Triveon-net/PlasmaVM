package services

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"
)

const (
	SessionCookieName = "gpuvm_session"
	SessionTTL        = 12 * time.Hour

	RoleAdmin    = "admin"
	RoleOperator = "operator"
	RoleViewer   = "viewer"
)

var (
	ErrInvalidCredentials = errors.New("invalid username or password")
	ErrInvalidSession     = errors.New("invalid or expired session")
)

type User struct {
	Username string
	password string
	Role     string
}

type Session struct {
	Username  string `json:"username"`
	Role      string `json:"role"`
	ExpiresAt int64  `json:"expires_at"`
}

type Auth struct {
	secret []byte
	users  map[string]User
}

func NewAuth(secret []byte, users ...User) *Auth {
	u := make(map[string]User, len(users))
	for _, user := range users {
		u[user.Username] = user
	}
	return &Auth{secret: secret, users: u}
}

// envLookup resolves configuration values. By default it reads the process
// environment; the Goravel config bootstrap swaps in a lookup that also sees
// values loaded from .env (with real process env taking precedence).
var envLookup = os.Getenv

func SetEnvLookup(fn func(string) string) {
	if fn != nil {
		envLookup = fn
	}
}

func Env(key, fallback string) string {
	return envOr(key, fallback)
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(envLookup(key)); v != "" {
		return v
	}
	return fallback
}

// NewAuthFromEnv builds the default credential set. The admin password defaults
// to "admin" for local development and must be overridden in real deployments.
func NewAuthFromEnv() *Auth {
	secret := envOr("APP_KEY", "gpuvm-dev-secret-change-me")
	users := []User{
		{Username: "admin", password: envOr("PANEL_ADMIN_PASSWORD", "admin"), Role: RoleAdmin},
	}
	if p := envOr("PANEL_OPERATOR_PASSWORD", ""); p != "" {
		users = append(users, User{Username: "operator", password: p, Role: RoleOperator})
	}
	if p := envOr("PANEL_VIEWER_PASSWORD", ""); p != "" {
		users = append(users, User{Username: "viewer", password: p, Role: RoleViewer})
	}
	return NewAuth([]byte(secret), users...)
}

var (
	defaultAuthOnce sync.Once
	defaultAuth     *Auth
)

func DefaultAuth() *Auth {
	defaultAuthOnce.Do(func() {
		defaultAuth = NewAuthFromEnv()
	})
	return defaultAuth
}

func hashPassword(password string) []byte {
	sum := sha256.Sum256([]byte(password))
	return sum[:]
}

func (a *Auth) Authenticate(username, password string) (Session, error) {
	user, ok := a.users[strings.TrimSpace(username)]
	if !ok {
		// Keep timing roughly constant for unknown users.
		subtle.ConstantTimeCompare(hashPassword(password), hashPassword("invalid"))
		return Session{}, ErrInvalidCredentials
	}
	if subtle.ConstantTimeCompare(hashPassword(password), hashPassword(user.password)) != 1 {
		return Session{}, ErrInvalidCredentials
	}
	return Session{
		Username:  user.Username,
		Role:      user.Role,
		ExpiresAt: time.Now().Add(SessionTTL).Unix(),
	}, nil
}

func (a *Auth) sign(payload string) string {
	mac := hmac.New(sha256.New, a.secret)
	mac.Write([]byte(payload))
	return base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
}

func (a *Auth) IssueToken(session Session) (string, error) {
	raw, err := json.Marshal(session)
	if err != nil {
		return "", err
	}
	payload := base64.RawURLEncoding.EncodeToString(raw)
	return payload + "." + a.sign(payload), nil
}

func (a *Auth) ParseToken(token string) (Session, error) {
	parts := strings.Split(token, ".")
	if len(parts) != 2 {
		return Session{}, ErrInvalidSession
	}
	expected := a.sign(parts[0])
	if subtle.ConstantTimeCompare([]byte(parts[1]), []byte(expected)) != 1 {
		return Session{}, ErrInvalidSession
	}
	raw, err := base64.RawURLEncoding.DecodeString(parts[0])
	if err != nil {
		return Session{}, ErrInvalidSession
	}
	var session Session
	if err := json.Unmarshal(raw, &session); err != nil {
		return Session{}, ErrInvalidSession
	}
	if session.Username == "" || session.Role == "" {
		return Session{}, ErrInvalidSession
	}
	if time.Now().Unix() >= session.ExpiresAt {
		return Session{}, fmt.Errorf("%w: token expired", ErrInvalidSession)
	}
	return session, nil
}

func CanWrite(role string) bool {
	return role == RoleAdmin || role == RoleOperator
}
