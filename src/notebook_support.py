"""Notebook display helpers, also usable by the dependency-light cell executor."""
import base64
from pathlib import Path
SINK=None


def show_table(frame):
    """Display a DataFrame in Jupyter or capture it for the cell executor.

    The optional SINK collects actual HTML/plain-text notebook outputs.
    """
    if SINK is not None:
        SINK.append({'output_type':'display_data','metadata':{},'data':{
            'text/plain':frame.to_string(index=False),'text/html':frame.to_html(index=False)}})
    else:
        from IPython.display import display
        display(frame)


def show_figure(path):
    """Display a saved PNG or capture its bytes as an embedded notebook output.
    """
    if SINK is not None:
        SINK.append({'output_type':'display_data','metadata':{},'data':{
            'image/png':base64.b64encode(Path(path).read_bytes()).decode(),
            'text/plain':Path(path).name}})
    else:
        from IPython.display import display,Image
        display(Image(filename=str(path)))
