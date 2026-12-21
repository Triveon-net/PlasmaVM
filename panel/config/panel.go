package config

import (
	"fmt"
	"os"
	"strings"

	"github.com/goravel/framework/facades"

	"github.com/gpuvm/gpuvm/panel/app/services"
)

func init() {
	config := facades.Config()
	config.Add("panel", map[string]any{
		"demo_mode":     config.EnvBool("PANEL_DEMO_MODE", false),
		"cluster_token": config.EnvString("CLUSTER_TOKEN", "gpuvm-dev-token"),
		"state_path":    config.EnvString("PANEL_STATE_PATH", ""),
		"cluster_name":  config.EnvString("CLUSTER_NAME", "gpuvm-cluster"),
	})

	// Goravel loads .env into its own config repository, not into os.Environ.
	// Bridge both for the service layer, with real process env taking precedence.
	services.SetEnvLookup(func(key string) string {
		if v, ok := os.LookupEnv(key); ok && strings.TrimSpace(v) != "" {
			return v
		}
		v := config.Env(key)
		if v == nil {
			return ""
		}
		return fmt.Sprintf("%v", v)
	})
}
