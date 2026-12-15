import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def doctor():
    """Check video tools, imports, and actual CUDA inference."""
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    for tool in ("ffmpeg", "ffprobe"):
        executable = shutil.which(tool)
        if not executable:
            raise typer.BadParameter(f"{tool} is missing from PATH")
        typer.echo(f"{tool}: {executable}")
    typer.echo(f"OpenCV: {cv2.__version__}")
    ort.preload_dlls(directory="")
    typer.echo(f"ONNX Runtime: {ort.__version__}")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "b"], ["c"])],
        "cuda_check",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 2]) for name in ("a", "b")],
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    with tempfile.TemporaryDirectory() as temp:
        model_path = Path(temp) / "check.onnx"
        onnx.save(model, model_path)
        session = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider"])
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA initialization failed; CPU fallback detected")
        values = np.ones((2, 2), dtype=np.float32)
        result = session.run(None, {"a": values, "b": values})[0]
        np.testing.assert_allclose(result, np.full((2, 2), 2, dtype=np.float32))
    typer.echo("CUDA inference: PASS")


@app.command()
def probe(video: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]):
    """Print video metadata using the system FFprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    typer.echo(json.dumps(json.loads(result.stdout), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    app()
