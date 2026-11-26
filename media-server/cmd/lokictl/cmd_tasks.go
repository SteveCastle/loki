package main

import "fmt"

type taskOption struct {
	Name        string   `json:"name"`
	Label       string   `json:"label"`
	Type        string   `json:"type"`
	Choices     []string `json:"choices,omitempty"`
	Default     any      `json:"default,omitempty"`
	Required    bool     `json:"required,omitempty"`
	Description string   `json:"description,omitempty"`
	// Path: the option names a folder, a file or files (a connector of that type in a graph).
	Path  string   `json:"path,omitempty"`
	Kinds []string `json:"kinds,omitempty"`
}

// taskPort is one typed connector of a task in a workflow graph.
type taskPort struct {
	Name        string   `json:"name"`
	Label       string   `json:"label,omitempty"`
	Type        string   `json:"type"`
	Accepts     []string `json:"accepts,omitempty"`
	Multi       bool     `json:"multi,omitempty"`
	Count       string   `json:"count,omitempty"`
	CountOption string   `json:"countOption,omitempty"`
	Choices     []string `json:"choices,omitempty"`
}

type taskInfo struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Category string `json:"category,omitempty"`
	// Inputs and Outputs are the task's connectors in a workflow graph (the
	// names `lokictl graph connect` takes); every option is one too, as an
	// input by its name and an output as opt:NAME.
	Inputs  []taskPort   `json:"inputs,omitempty"`
	Outputs []taskPort   `json:"outputs,omitempty"`
	Options []taskOption `json:"options"`
}

type tasksResponse struct {
	Tasks []taskInfo `json:"tasks"`
}

func init() {
	register(command{
		group: "task", name: "list",
		summary: "List all server tasks with their option schemas (GET /tasks)",
		run: func(a *App, args []string) int {
			var out tasksResponse
			if err := a.Client.DoJSON("GET", "/tasks", nil, &out); err != nil {
				return a.Fail(err)
			}
			if a.Table {
				return a.PrintJSON(out.Tasks)
			}
			return a.PrintJSON(out)
		},
	})
	register(command{
		group: "task", name: "show", args: "<id>",
		summary: "Show one task's option schema",
		run: func(a *App, args []string) int {
			if len(args) != 1 {
				return a.Usage(nil, "usage: lokictl task show <id>")
			}
			var out tasksResponse
			if err := a.Client.DoJSON("GET", "/tasks", nil, &out); err != nil {
				return a.Fail(err)
			}
			for _, t := range out.Tasks {
				if t.ID == args[0] {
					return a.PrintJSON(t)
				}
			}
			return a.Fail(fmt.Errorf("unknown task %q — see: lokictl task list", args[0]))
		},
	})
}
