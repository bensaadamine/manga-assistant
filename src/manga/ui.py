"""The web UI: volumes in -> dataset -> LoRA -> drawing, without touching a terminal.

    1 Volumes   drop PDFs / zips, name the series      -> configs/<series>.yaml
    2 Dataset   scripts/prepare_series.py, live log     -> data/datasets/<series>/
    3 Train     scripts/train_lora.py (kohya), live log -> models/loras/<series>/*.safetensors
    4 Draw      reference + outline + checkpoint         -> outputs/app/<date>/

Every button calls the same scripts as the command line, so the UI adds no second
way of doing things: it fills in the flags. Served by scripts/serve.py at /ui.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr

from . import library, registry
from . import series as series_mod
from .config import ROOT, load
from .jobs import Busy, JobRunner
from .service import ModelService

STAGES = ["(resume)", "pages", "panels", "magi", "crops", "tag", "filter"]
NO_LORA = "none (B3 baseline)"

# ------------------------------------------------------------------ look
# Presentation theme. Only appearance lives here: nothing below changes what a
# component does, only how it is drawn.
INK, PAPER, PAPER_2 = "#16171B", "#F7F4EC", "#ECE6D8"
RED, RED_SOFT, TEXT, BORDER = "#C8102E", "#FF6B7D", "#4A4A52", "#D3CCBC"

_LOOK = dict(
    body_background_fill=PAPER, body_text_color=TEXT, body_text_color_subdued=TEXT,
    background_fill_primary=PAPER, background_fill_secondary=PAPER_2,
    block_background_fill=PAPER, block_border_color=BORDER, block_border_width="2px",
    block_radius="16px", container_radius="16px", block_shadow="none",
    block_label_background_fill=PAPER, block_label_text_color=TEXT,
    block_label_border_color=BORDER, block_title_text_color=TEXT, block_info_text_color=TEXT,
    border_color_primary=BORDER, border_color_accent=RED,
    color_accent=RED, color_accent_soft=PAPER_2, link_text_color=RED,
    link_text_color_hover=INK, loader_color=RED, shadow_drop="none", shadow_drop_lg="none",
    panel_background_fill=PAPER, panel_border_color=BORDER, panel_border_width="2px",
    input_background_fill=PAPER, input_border_color=BORDER, input_border_width="2px",
    input_border_color_focus=RED, input_shadow_focus=f"0 0 0 3px {RED}33",
    input_placeholder_color="#8A8790", slider_color=RED,
    checkbox_background_color_selected=RED, checkbox_border_color_selected=RED,
    checkbox_border_color_focus=RED, table_border_color=BORDER,
    # radio / checkbox chips default to the secondary-button fill, i.e. ink: keep them paper
    checkbox_label_background_fill=PAPER, checkbox_label_background_fill_hover=PAPER_2,
    checkbox_label_background_fill_selected=PAPER_2, checkbox_label_border_color=BORDER,
    checkbox_label_border_color_selected=RED, checkbox_label_text_color=TEXT,
    checkbox_label_text_color_selected=INK,
    code_background_fill=PAPER_2, stat_background_fill=RED, accordion_text_color=TEXT,
    button_large_radius="999px", button_medium_radius="999px", button_small_radius="999px",
    button_large_text_weight="600", button_medium_text_weight="600",
    button_small_text_weight="600",
    button_primary_background_fill=RED, button_primary_background_fill_hover="#A50D26",
    button_primary_text_color=PAPER, button_primary_border_color=RED,
    button_primary_border_color_hover="#A50D26", button_primary_shadow="none",
    button_secondary_background_fill=INK, button_secondary_background_fill_hover="#2C2D33",
    button_secondary_text_color=PAPER, button_secondary_text_color_hover=PAPER,
    button_secondary_border_color=INK, button_secondary_border_color_hover="#2C2D33",
    button_secondary_shadow="none",
    button_cancel_background_fill=PAPER, button_cancel_background_fill_hover=PAPER_2,
    button_cancel_text_color=RED, button_cancel_border_color=RED,
)


def _theme() -> gr.themes.Base:
    """Same colours in light and dark mode: the app is always paper and ink."""
    t = gr.themes.Base(
        font=[gr.themes.GoogleFont("Inter", weights=(400, 600)), "system-ui", "sans-serif"],
        font_mono=["ui-monospace", "Consolas", "monospace"],
    )
    # Only set what this Gradio version knows, so a renamed variable is skipped, not fatal.
    look = {k: v for k, v in _LOOK.items() if hasattr(t, k)}
    look |= {f"{k}_dark": v for k, v in look.items() if hasattr(t, f"{k}_dark")}
    return t.set(**look)


HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        'family=Oswald:wght@600;700&display=swap">')

CSS = f"""
.gradio-container {{ background: {PAPER} !important; }}
#dl-header {{ background: {INK}; border-radius: 16px; padding: 28px 32px 26px;
              border: none !important; }}
#dl-header .dl-eyebrow {{ color: {RED_SOFT}; font: 600 12px/1 Inter, sans-serif;
                          letter-spacing: 4px; text-transform: uppercase; margin: 0 0 10px; }}
#dl-header .dl-title {{ color: {PAPER}; font: 700 44px/1 Oswald, Inter, sans-serif;
                        letter-spacing: 1px; text-transform: uppercase; margin: 0; }}
#dl-header .dl-sub {{ color: #BDB8AC; font: 400 16px/1.4 Inter, sans-serif; margin: 10px 0 0; }}
.prose h1, .prose h2, .prose h3, .prose h4 {{ font-family: Oswald, Inter, sans-serif;
    font-weight: 600; text-transform: uppercase; letter-spacing: 1px; color: {INK}; }}
button[role="tab"] {{ font-family: Oswald, Inter, sans-serif !important; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1px; font-size: 15px; color: {TEXT} !important; }}
button[role="tab"][aria-selected="true"], button[role="tab"].selected {{
    color: {RED} !important; border-color: {RED} !important; }}
button[role="tab"][aria-selected="true"]::after, button[role="tab"].selected::after {{
    background: {RED} !important; height: 3px !important; }}
.block.dl-status {{ background: {PAPER_2} !important; border: none !important;
                   border-radius: 12px; padding: 10px 14px !important; }}
.block.dl-status:has(span.md:empty) {{ display: none; }}  /* no empty bar before a message */
.dl-status p {{ font: 400 15px/1.5 Inter, sans-serif; color: {TEXT}; margin: 0; }}
.dl-log textarea {{ font-family: ui-monospace, Consolas, monospace !important; font-size: 13px;
    background: {PAPER_2} !important; }}
/* gallery thumbnails inherit the button radius (999px): square them off again */
.dl-gallery button, .dl-gallery .thumbnail-item, .dl-gallery img {{ border-radius: 8px !important; }}
.dl-gallery, .dl-gallery .grid-wrap, .dl-gallery .image-container,
.dl-gallery .image-frame, .dl-gallery .upload-container {{ background: {PAPER_2} !important; }}
"""


# Gradio 5 takes the look on gr.Blocks. Gradio 6 ignores it there and resets it when
# the app is mounted under /ui, so api.py hands it to gr.mount_gradio_app instead.
GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6


def style() -> dict:
    return dict(theme=_theme(), css=CSS, head=HEAD)


def mount_kwargs() -> dict:
    """Extra gr.mount_gradio_app arguments: the look on Gradio 6, nothing on Gradio 5."""
    return style() if GRADIO_6 else {}


def _header() -> str:
    return ('<div class="dl-eyebrow">AI assistant for mangaka</div>'
            '<h1 class="dl-title">Doppelinker</h1>'
            '<p class="dl-sub">Meet your inking double.</p>')


def _report(name: str, root: Path) -> dict:
    info = registry.series(root).get(name)
    if not info:
        return {}
    cfg = load(str(root / "configs" / info["config"]))
    p = root / f"{cfg.paths.dataset}_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def build(service: ModelService, jobs: JobRunner, root: Path = ROOT) -> gr.Blocks:
    root = Path(root)
    lib_max = int(service.cfg.get("library", {}).get("max_items", library.DEFAULT_MAX))

    # ------------------------------------------------------------ helpers
    def series_names():
        return sorted(registry.series(root))

    def ckpt_choices(name):
        return [NO_LORA] + (registry.checkpoints(name, root) if name else [])

    def default_ckpt(name):
        p = registry.promoted(name, root) if name else None
        cks = ckpt_choices(name)
        return p["lora"] if p and p["lora"] in cks else (cks[1] if len(cks) > 1 else NO_LORA)

    def header():
        models = "loaded" if service.loaded() else "not loaded (first drawing takes ~1 min)"
        return f"**Job:** {jobs.status()}  ·  **Models:** {models}"

    def on_series(name):
        rep = _report(name, root)
        steps, every = series_mod.suggested_steps(rep.get("images_per_epoch", 4700))
        p = registry.promoted(name, root) if name else None
        return (gr.Dropdown(choices=ckpt_choices(name), value=default_ckpt(name)),
                rep or {"note": "no dataset yet - run tab 2"},
                steps, every,
                f"Promoted: `{p['lora']}` (scale {p['scale']})" if p else "Promoted: none")

    def config_of(name):
        if not name:
            raise gr.Error("pick a series first")
        return registry.series(root)[name]["config"]

    def start_job(label, cmd):
        try:
            jobs.start(label, cmd)
        except Busy as e:
            raise gr.Error(str(e))
        return header()

    def poll():
        log = jobs.tail()
        return header(), log, log

    # ---------------------------------------------------------------- tabs
    with gr.Blocks(title="Doppelinker", **({} if GRADIO_6 else style())) as demo:
        gr.HTML(_header(), elem_id="dl-header")
        with gr.Row():
            names = series_names()
            series_dd = gr.Dropdown(names, value=names[0] if names else None,
                                    label="Series", scale=3)
            refresh_btn = gr.Button("↻ Refresh", scale=0)
        status_md = gr.Markdown(header(), elem_classes=["dl-status"])

        # 1 ------------------------------------------------------- volumes
        with gr.Tab("1 · Volumes"):
            gr.Markdown("Drop the series' volumes: one **PDF** or one **zip of page images** "
                        "per volume (chapter folders inside a zip are fine, read in natural order).")
            with gr.Row():
                new_name = gr.Textbox(label="Series name", placeholder="vagabond")
                new_trigger = gr.Textbox(label="Trigger word", placeholder="vgbstyle",
                                         info="One made-up word; the LoRA learns the style under it.")
                head_drop = gr.Number(0, precision=0, label="Skip first pages / volume",
                                      info="cover, colour plates")
                tail_drop = gr.Number(0, precision=0, label="Skip last pages / volume",
                                      info="afterword, ads")
            vols = gr.File(file_count="multiple", file_types=[".pdf", ".zip"], label="Volumes")
            create_btn = gr.Button("Create series", variant="primary")
            create_msg = gr.Markdown(elem_classes=["dl-status"])

        # 2 ------------------------------------------------------- dataset
        with gr.Tab("2 · Dataset"):
            gr.Markdown("Pages → panels → Magi character crops → WD14 captions → tag filter. "
                        "Each stage is skipped if already done. Magi uses the GPU.")
            with gr.Row():
                limit = gr.Number(0, precision=0, label="Smoke test: first N pages / volume (0 = all)")
                redo = gr.Dropdown(STAGES, value=STAGES[0], label="Redo from stage")
            with gr.Row():
                prep_btn = gr.Button("Build dataset", variant="primary")
                stop1 = gr.Button("Stop job", variant="stop")
            log1 = gr.Textbox(label="Log", lines=18, max_lines=18, autoscroll=True,
                              elem_classes=["dl-log"])
            report = gr.JSON(label="Dataset report")

        # 3 --------------------------------------------------------- train
        with gr.Tab("3 · Train"):
            gr.Markdown("kohya sd-scripts LoRA. Steps default to ~2.5 epochs of the dataset, "
                        "with 10 checkpoints to choose from in tab 4.")
            with gr.Row():
                steps = gr.Number(12000, precision=0, label="Total steps")
                every = gr.Number(1200, precision=0, label="Save a checkpoint every")
                sd_scripts = gr.Textbox(str((root.parent / "sd-scripts")), label="sd-scripts folder")
                use_mlflow = gr.Checkbox(True, label="Log to MLflow")
            with gr.Row():
                train_btn = gr.Button("Train LoRA", variant="primary")
                stop2 = gr.Button("Stop job", variant="stop")
                dvc_btn = gr.Button("Version dataset + LoRAs with DVC")
            log2 = gr.Textbox(label="Log", lines=18, max_lines=18, autoscroll=True,
                              elem_classes=["dl-log"])

        # 4 ---------------------------------------------------------- draw
        with gr.Tab("4 · Draw"):
            ref_paths = gr.State([])
            out_paths = gr.State([])
            with gr.Row():
                with gr.Column():
                    ref_img = gr.Image(type="filepath", label="Character reference",
                                       sources=["upload", "clipboard"], height=300,
                                       elem_classes=["dl-gallery"])
                    ref_gal = gr.Gallery(label=f"Saved references (last {lib_max})",
                                         columns=6, height=160, allow_preview=False,
                                         object_fit="contain", elem_classes=["dl-gallery"])
                    clean_ref = gr.Checkbox(True, label="Whiten background + greyscale the reference")
                with gr.Column():
                    out_img = gr.Image(type="filepath", label="Pose outline",
                                       sources=["upload", "clipboard"], height=300,
                                       elem_classes=["dl-gallery"])
                    out_gal = gr.Gallery(label=f"Saved outlines (last {lib_max})",
                                         columns=6, height=160, allow_preview=False,
                                         object_fit="contain", elem_classes=["dl-gallery"])
                    kind = gr.Radio(["digital", "photo"], value="digital",
                                    label="Outline is", info="photo = phone picture of a paper sketch")
            with gr.Row():
                ckpt = gr.Dropdown([NO_LORA], value=NO_LORA, label="LoRA checkpoint", scale=3)
                lora_scale = gr.Slider(0, 1.5, 1.0, step=0.05, label="LoRA strength")
            promoted_md = gr.Markdown(elem_classes=["dl-status"])
            description = gr.Textbox(label="Character (clothes, body - not the head)",
                                     placeholder="1boy, solo, white collared shirt, black necktie, "
                                                 "suspenders, black trousers, black boots")
            with gr.Row():
                pose = gr.Textbox(label="Pose (optional)", placeholder="standing, arms crossed")
                neg_props = gr.Textbox(label="Never draw (optional)", placeholder="bag, weapon")
            with gr.Accordion("Advanced (frozen POC values)", open=False):
                g = service.cfg.generation
                with gr.Row():
                    seed = gr.Number(g.seed, precision=0, label="Seed")
                    n = gr.Slider(1, 4, 2, step=1, label="Images")
                    ip = gr.Slider(0, 1, g.ip_scale, step=0.05, label="ip_scale (reference)")
                    cn = gr.Slider(0, 1.5, g.cn_scale, step=0.05, label="cn_scale (outline)")
            with gr.Row():
                draw_btn = gr.Button("Draw", variant="primary")
                cmp_btn = gr.Button("Compare all checkpoints (1 image each)")
                promote_btn = gr.Button("Promote this checkpoint")
            result = gr.Gallery(label="Result", columns=4, height=520, object_fit="contain",
                                elem_classes=["dl-gallery"])
            record = gr.JSON(label="Run record (saved next to each image)")

        # ---------------------------------------------------------- events
        def refresh_lib():
            r, o = library.items("refs", root), library.items("outlines", root)
            return [str(p) for p in r], [str(p) for p in r], [str(p) for p in o], [str(p) for p in o]

        def pick(paths, evt: gr.SelectData):
            p = paths[evt.index]
            library.touch(p)
            return p

        def create(name, trig, hd, td, files):
            try:
                p = series_mod.create(name.strip().lower(), trig.strip().lower(),
                                      files or [], hd or 0, td or 0, root)
            except (ValueError, FileExistsError) as e:
                raise gr.Error(str(e))
            names = series_names()
            return (gr.Dropdown(choices=names, value=name.strip().lower()),
                    f"Created `{p.relative_to(root).as_posix()}`. Next: tab 2.")

        def prepare(name, lim, stage):
            cmd = [sys.executable, "scripts/prepare_series.py", "--config", config_of(name)]
            if lim:
                cmd += ["--limit", int(lim)]
            if stage != STAGES[0]:
                cmd += ["--from", stage]
            return start_job(f"prepare_{name}", cmd)

        def train(name, st, ev, sd, wb):
            if not (Path(sd) / "train_network.py").exists():
                raise gr.Error(f"train_network.py not found in {sd}")
            cmd = [sys.executable, "scripts/train_lora.py", "--config", config_of(name),
                   "--scripts", sd, "--steps", int(st), "--save-every", int(ev)]
            return start_job(f"train_{name}", cmd + (["--mlflow"] if wb else []))

        def version(name):
            return start_job(f"dvc_{name}", [sys.executable, "scripts/dvc_version.py",
                                             "--config", config_of(name)])

        def stop():
            jobs.stop()
            return header()

        def inputs_ok(ref, out):
            if not ref or not out:
                raise gr.Error("need a reference and an outline")
            return (library.add(ref, "refs", root, lib_max),
                    library.add(out, "outlines", root, lib_max))

        def kwargs(name, ref, out, clean, k, desc, ps, neg, sd, ipv, cnv):
            r, o = inputs_ok(ref, out)
            return dict(reference=r, outline=o, clean_reference=clean, outline_kind=k,
                        description=desc or "", pose=ps or "", negative_props=neg or "",
                        trigger=registry.series(root).get(name, {}).get("trigger", ""),
                        seed=int(sd), ip_scale=ipv, cn_scale=cnv)

        common = [series_dd, ref_img, out_img, clean_ref, kind, description, pose, neg_props,
                  seed, ip, cn]

        def draw(name, ref, out, clean, k, desc, ps, neg, sd, ipv, cnv, ck, ls, num):
            kw = kwargs(name, ref, out, clean, k, desc, ps, neg, sd, ipv, cnv)
            try:
                imgs, rec = service.generate(lora=None if ck == NO_LORA else ck,
                                             lora_scale=ls, n=int(num), **kw)
            except Busy as e:
                raise gr.Error(str(e))
            return ([(im, f"seed {im.info.get('seed')}") for im in imgs], rec, header(),
                    *refresh_lib())

        def compare(name, ref, out, clean, k, desc, ps, neg, sd, ipv, cnv, ls):
            kw = kwargs(name, ref, out, clean, k, desc, ps, neg, sd, ipv, cnv)
            cks = [None] + sorted(registry.checkpoints(name, root))
            try:
                pairs = service.compare(cks, lora_scale=ls, **kw)
            except Busy as e:
                raise gr.Error(str(e))
            return pairs, {"compared": [c or "none" for c in cks], "seed": int(sd)}, header(), \
                *refresh_lib()

        def promote(name, ck, ls):
            if not name or ck == NO_LORA:
                raise gr.Error("pick a series and a checkpoint")
            p = registry.promote(name, ck, ls, root)
            return f"Promoted: `{p['lora']}` (scale {p['scale']}) - commit configs/registry.yaml"

        lib_outputs = [ref_paths, ref_gal, out_paths, out_gal]
        series_out = [ckpt, report, steps, every, promoted_md]

        demo.load(on_series, series_dd, series_out).then(refresh_lib, None, lib_outputs)
        series_dd.change(on_series, series_dd, series_out)
        refresh_btn.click(lambda: gr.Dropdown(choices=series_names()), None, series_dd) \
            .then(on_series, series_dd, series_out).then(refresh_lib, None, lib_outputs)
        create_btn.click(create, [new_name, new_trigger, head_drop, tail_drop, vols],
                         [series_dd, create_msg])
        prep_btn.click(prepare, [series_dd, limit, redo], status_md)
        train_btn.click(train, [series_dd, steps, every, sd_scripts, use_mlflow], status_md)
        dvc_btn.click(version, series_dd, status_md)
        stop1.click(stop, None, status_md)
        stop2.click(stop, None, status_md)
        ref_gal.select(pick, ref_paths, ref_img)
        out_gal.select(pick, out_paths, out_img)
        draw_btn.click(draw, common + [ckpt, lora_scale, n],
                       [result, record, status_md] + lib_outputs)
        cmp_btn.click(compare, common + [lora_scale], [result, record, status_md] + lib_outputs)
        promote_btn.click(promote, [series_dd, ckpt, lora_scale], promoted_md)
        gr.Timer(2.0).tick(poll, None, [status_md, log1, log2])

    return demo
