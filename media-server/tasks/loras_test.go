package tasks

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// writeST writes a header-only safetensors file (zero-length tensors are enough for the scan).
func writeST(t *testing.T, path string, names []string, meta map[string]string) {
	t.Helper()
	h := map[string]any{}
	for _, n := range names {
		h[n] = map[string]any{"dtype": "BF16", "shape": []int{0}, "data_offsets": []int{0, 0}}
	}
	if meta != nil {
		h["__metadata__"] = meta
	}
	b, _ := json.Marshal(h)
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	_ = binary.Write(f, binary.LittleEndian, uint64(len(b)))
	_, _ = f.Write(b)
}

func TestListLoras(t *testing.T) {
	root := t.TempDir()
	runs := filepath.Join(root, "runs")
	extra := filepath.Join(root, "models", "loras")
	old := loraSearchDirs
	loraSearchDirs = func() []string { return []string{runs, extra, filepath.Join(root, "missing")} }
	defer func() { loraSearchDirs = old }()

	moss := []string{"diffusion_model.layers.0.proj.q.lora_down.weight", "diffusion_model.layers.0.proj.q.lora_up.weight", "diffusion_model.layers.0.proj.q.alpha"}
	rec, _ := json.Marshal(map[string]any{"loki": 1, "tool": "loki-tune", "name": "zkx", "trigger": "zkx", "base_model": "kromoss_bf16.safetensors", "rank": 16, "step": 500, "steps": 500})
	_ = os.MkdirAll(filepath.Join(runs, "zkx"), 0o755)
	_ = os.WriteFile(filepath.Join(runs, "zkx", "run.json"), []byte("{}"), 0o644)
	writeST(t, filepath.Join(runs, "zkx", "zkx.safetensors"), moss, map[string]string{"loki": string(rec)})
	writeST(t, filepath.Join(runs, "zkx", "checkpoints", "step-000250", "zkx-step000250.safetensors"), moss, nil)
	writeST(t, filepath.Join(runs, "zkx", "checkpoints", "step-000250", "state.safetensors"), []string{"params", "adam_m"}, nil)
	// PEFT naming, ComfyUI prefix: still MOSS-Image
	writeST(t, filepath.Join(extra, "peft_style.safetensors"), []string{"transformer.layers.3.proj.ffn_down.lora_A.weight", "transformer.layers.3.proj.ffn_down.lora_B.weight"}, map[string]string{"ss_network_dim": "32"})
	// an SD 1.5 LoRA (attention on the first level): listed, no architecture loki-dream applies
	writeST(t, filepath.Join(extra, "sdxl.safetensors"), []string{"lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight"}, nil)
	// not a LoRA
	writeST(t, filepath.Join(extra, "model.safetensors"), []string{"layers.0.proj.q.weight"}, nil)

	got := ListLoras()
	if len(got.Dirs) != 2 {
		t.Errorf("dirs: %v", got.Dirs)
	}
	byFile := map[string]LoraInfo{}
	for _, l := range got.Loras {
		byFile[l.File] = l
	}
	if len(got.Loras) != 4 {
		t.Fatalf("loras: %+v", got.Loras)
	}
	z := byFile["zkx.safetensors"]
	if z.Arch != "moss" || z.Trigger != "zkx" || z.BaseModel != "kromoss_bf16.safetensors" || z.Step != 500 || z.Checkpoint || z.Run != "zkx" || z.Rank != 16 {
		t.Errorf("final: %+v", z)
	}
	c := byFile["zkx-step000250.safetensors"]
	if !c.Checkpoint || c.Run != "zkx" || c.Arch != "moss" {
		t.Errorf("checkpoint: %+v", c)
	}
	if p := byFile["peft_style.safetensors"]; p.Arch != "moss" || p.Rank != 32 || p.Name != "peft_style" {
		t.Errorf("peft: %+v", p)
	}
	if s := byFile["sdxl.safetensors"]; s.Arch != "" {
		t.Errorf("sdxl: %+v", s)
	}
	// a run's final LoRA comes right before its checkpoints
	for i, l := range got.Loras {
		if l.File == "zkx.safetensors" && (i+1 >= len(got.Loras) || got.Loras[i+1].File != "zkx-step000250.safetensors") {
			t.Errorf("order: %+v", got.Loras)
		}
	}
}

func TestListLoraRuns(t *testing.T) {
	data := t.TempDir()
	old := loraTrainingRoot
	loraTrainingRoot = func() string { return filepath.Join(data, "loras") }
	defer func() { loraTrainingRoot = old }()
	run := filepath.Join(data, "loras", "inkwash")
	_ = os.MkdirAll(run, 0o755)
	_ = os.WriteFile(filepath.Join(run, "run.json"), []byte(`{"name":"inkwash","kind":"style","trigger":"inkwash","model":"C:/m/kromoss_bf16.safetensors","rank":16,"resolution":1024,"lr":5e-05,"steps":1000,"items":[{},{},{}]}`), 0o644)
	for _, s := range []string{"000250", "000500"} {
		d := filepath.Join(run, "checkpoints", "step-"+s)
		writeST(t, filepath.Join(d, "state.safetensors"), []string{"params"}, nil)
		writeST(t, filepath.Join(d, "inkwash-step"+s+".safetensors"), []string{"diffusion_model.layers.0.proj.q.lora_down.weight"}, nil)
		_ = os.MkdirAll(filepath.Join(run, "samples"), 0o755)
		_ = os.WriteFile(filepath.Join(run, "samples", "step-"+s+"_1.png"), nil, 0o644)
		_ = os.WriteFile(filepath.Join(run, "samples", "step-"+s+"_0.png"), nil, 0o644)
	}
	// a checkpoint without optimizer state cannot be resumed
	_ = os.MkdirAll(filepath.Join(run, "checkpoints", "step-000600"), 0o755)
	_ = os.WriteFile(filepath.Join(run, "log.jsonl"), []byte("{\"step\":499,\"avg\":0.41}\n{\"step\":500,\"avg\":0.40}\n"), 0o644)
	runs := ListLoraRuns()
	if len(runs) != 1 {
		t.Fatalf("runs: %+v", runs)
	}
	r := runs[0]
	if r.Name != "inkwash" || r.Kind != "style" || r.Model != "kromoss_bf16.safetensors" || r.Steps != 1000 || r.Images != 3 || r.Step != 500 || r.Loss != 0.40 || r.Finished {
		t.Errorf("run: %+v", r)
	}
	if len(r.Checkpoints) != 2 || r.Checkpoints[1].Step != 500 || len(r.Checkpoints[1].Samples) != 2 || filepath.Base(r.Checkpoints[1].Lora) != "inkwash-step000500.safetensors" {
		t.Errorf("checkpoints: %+v", r.Checkpoints)
	}
}

func TestLoraArch(t *testing.T) {
	cases := []struct {
		want  string
		names []string
	}{
		{"moss", []string{"diffusion_model.layers.0.proj.q.lora_down.weight"}},
		{"krea2", []string{"diffusion_model.blocks.3.attn.wq.lora_A.weight"}},
		{"krea2", []string{"transformer.transformer_blocks.0.attn.to_gate.lora_A.weight"}},
		{"krea2", []string{"lora_unet_blocks_7_attn_wo.lora_down.weight"}},
		{"flux2", []string{"diffusion_model.double_blocks.4.img_attn.qkv.lora_A.weight", "diffusion_model.single_blocks.19.linear1.lora_A.weight"}},
		{"flux2", []string{"lora_unet_double_blocks_0_img_mlp_0.lora_down.weight"}},
		{"flux2", []string{"transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight"}},
		{"flux1", []string{"diffusion_model.double_blocks.18.img_attn.qkv.lora_A.weight"}},    // FLUX.1 (19 double blocks)
		{"flux1", []string{"transformer.single_transformer_blocks.0.proj_mlp.lora_A.weight"}}, // FLUX.1 diffusers
		{"flux1", []string{"lora_unet_double_blocks_0_img_mod_lin.lora_down.weight"}},         // per-block modulation
		{"anima", []string{"diffusion_model.blocks.0.self_attn.output_proj.lora_A.weight"}},
		{"anima", []string{"lora_unet_blocks_0_mlp_layer1.lora_down.weight", "lora_te_layers_0_self_attn_q_proj.lora_down.weight"}},
		{"sdxl", []string{"lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q.lora_down.weight"}},
		{"sdxl", []string{"lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"}},
		{"sdxl", []string{"unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_A.weight"}},
		{"", []string{"lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight"}}, // SD 1.5
		{"h3", []string{"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", "diffusion_model.blocks.0.mlp.fc1.lora_A.weight"}},
		{"", []string{"blocks.0.self_attn.q.lora_A.weight"}}, // Wan
	}
	for _, c := range cases {
		if got := loraArch(c.names); got != c.want {
			t.Errorf("%v: got %q, want %q", c.names, got, c.want)
		}
	}
}

func TestSplitLoraSpec(t *testing.T) {
	for _, c := range [][3]string{
		{`C:\l\x.safetensors:0.8`, `C:\l\x.safetensors`, "0.8"},
		{`C:\l\x.safetensors`, `C:\l\x.safetensors`, ""},
		{"/l/x.safetensors:1", "/l/x.safetensors", "1"},
	} {
		if p, s := splitLoraSpec(c[0]); p != c[1] || s != c[2] {
			t.Errorf("%s: %q %q", c[0], p, s)
		}
	}
}

func TestFittingLoras(t *testing.T) {
	dir := t.TempDir()
	moss := filepath.Join(dir, "moss.safetensors")
	sdxl := filepath.Join(dir, "sdxl.safetensors")
	odd := filepath.Join(dir, "odd.safetensors")
	writeST(t, moss, []string{"diffusion_model.layers.0.proj.q.lora_down.weight"}, nil)
	writeST(t, sdxl, []string{"lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q.lora_down.weight"}, nil)
	writeST(t, odd, []string{"something.lora_down.weight"}, nil)
	specs := []string{moss + ":0.5", sdxl, odd}
	var notes []string
	got := fittingLoras(specs, "sdxl", func(s string) { notes = append(notes, s) })
	if len(got) != 2 || got[0] != sdxl || got[1] != odd {
		t.Errorf("sdxl model: %v", got)
	}
	if len(notes) != 1 || notes[0] != "LoRA moss.safetensors is for MOSS-Image, the model is SDXL: not used" {
		t.Errorf("notes: %v", notes)
	}
	if got := fittingLoras(specs, "", func(string) {}); len(got) != 3 {
		t.Errorf("unknown model: %v", got)
	}
}
