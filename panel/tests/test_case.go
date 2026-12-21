package tests

import (
	"github.com/goravel/framework/testing"

	"github.com/gpuvm/gpuvm/panel/bootstrap"
)

func init() {
	bootstrap.Boot()
}

type TestCase struct {
	testing.TestCase
}
