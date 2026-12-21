package main

import (
	"github.com/gpuvm/gpuvm/panel/bootstrap"
)

func main() {
	app := bootstrap.Boot()

	app.Start()
}
