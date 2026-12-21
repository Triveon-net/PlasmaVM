package services

import (
	"errors"
	"testing"
	"time"
)

func TestAuthTokenRoundtrip(t *testing.T) {
	auth := NewAuth([]byte("test-secret"), User{Username: "admin", password: "pw", Role: RoleAdmin})
	session := Session{Username: "admin", Role: RoleAdmin, ExpiresAt: time.Now().Add(time.Hour).Unix()}
	token, err := auth.IssueToken(session)
	if err != nil {
		t.Fatalf("IssueToken: %v", err)
	}
	parsed, err := auth.ParseToken(token)
	if err != nil {
		t.Fatalf("ParseToken: %v", err)
	}
	if parsed.Username != "admin" || parsed.Role != RoleAdmin || parsed.ExpiresAt != session.ExpiresAt {
		t.Fatalf("unexpected parsed session: %+v", parsed)
	}
}

func TestAuthTokenTampering(t *testing.T) {
	auth := NewAuth([]byte("test-secret"), User{Username: "admin", password: "pw", Role: RoleAdmin})
	session := Session{Username: "admin", Role: RoleAdmin, ExpiresAt: time.Now().Add(time.Hour).Unix()}
	token, err := auth.IssueToken(session)
	if err != nil {
		t.Fatalf("IssueToken: %v", err)
	}
	if _, err := auth.ParseToken(token + "x"); !errors.Is(err, ErrInvalidSession) {
		t.Fatalf("tampered signature should fail, got %v", err)
	}
	if _, err := auth.ParseToken("garbage"); !errors.Is(err, ErrInvalidSession) {
		t.Fatalf("malformed token should fail, got %v", err)
	}
	other := NewAuth([]byte("different-secret"), User{Username: "admin", password: "pw", Role: RoleAdmin})
	if _, err := other.ParseToken(token); !errors.Is(err, ErrInvalidSession) {
		t.Fatalf("token signed with other secret should fail, got %v", err)
	}
}

func TestAuthTokenExpiry(t *testing.T) {
	auth := NewAuth([]byte("test-secret"), User{Username: "admin", password: "pw", Role: RoleAdmin})
	expired := Session{Username: "admin", Role: RoleAdmin, ExpiresAt: time.Now().Add(-time.Minute).Unix()}
	token, err := auth.IssueToken(expired)
	if err != nil {
		t.Fatalf("IssueToken: %v", err)
	}
	if _, err := auth.ParseToken(token); !errors.Is(err, ErrInvalidSession) {
		t.Fatalf("expired token should fail, got %v", err)
	}
}
