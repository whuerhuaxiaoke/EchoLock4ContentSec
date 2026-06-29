from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CHECKPOINT = Path("artifacts/smoke/checkpoint.pt")


def build_app(checkpoint: str | Path = DEFAULT_CHECKPOINT):
    import gradio as gr

    checkpoint = Path(checkpoint)

    def predict(audio_path):
        if audio_path is None:
            return "Upload an audio file.", {}, None
        if not checkpoint.exists():
            msg = f"Checkpoint not found: {checkpoint}. Run smoke training first when training is permitted."
            return msg, {"status": "missing_checkpoint", "checkpoint": str(checkpoint)}, None
        from echolock.infer import infer_audio

        report = infer_audio(checkpoint, audio_path)
        summary = f"{report['label']} | spoof {report['prob_spoof']:.3f} | frontend {report['frontend']} | backend {report['backend']}"
        report_path = Path("artifacts/demo_report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return summary, report, str(report_path)

    with gr.Blocks(title="EchoLock") as demo:
        gr.Markdown("# EchoLock")
        gr.Markdown(
            "Requires a trained checkpoint for scoring. Privacy boundary: raw audio is not stored by default; "
            "semantic tokens are discarded before detection; the fallback tokenizer is a smoke-demo proxy only "
            "and is not SafeEar-equivalent."
        )
        audio = gr.Audio(type="filepath", label="Audio")
        run = gr.Button("Analyze")
        summary = gr.Textbox(label="Result")
        report = gr.JSON(label="JSON report")
        download = gr.File(label="Download report")
        run.click(predict, inputs=[audio], outputs=[summary, report, download])
    return demo


def main() -> None:
    app = build_app()
    app.launch()


if __name__ == "__main__":
    main()
