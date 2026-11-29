"""Execute ordinary Python notebook cells and save their actual outputs.

Uses the active Python environment, shared globals, stdout capture, and the
package display helpers. No Jupyter kernel installation is needed for this runner.
The notebook also opens normally in Jupyter after installing requirements.
"""
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/.matplotlib'))
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'src'))
import notebook_support


def main():
    """Execute notebook code cells sequentially and record their actual outputs.

    Use one shared namespace, capture stdout and display helpers, and stop on
    an exception. Save execution counts/outputs after all cells succeed. Default
    notebook settings rebuild evidence without retraining or private-cache access.
    """
    path=ROOT/'Final_Analysis.ipynb'
    notebook=json.loads(path.read_text())
    namespace={'__name__':'__main__'}
    old_cwd=Path.cwd()
    os.chdir(ROOT)
    count=0
    started=time.monotonic()
    try:
        for cell in notebook['cells']:
            if cell['cell_type']!='code':continue
            count+=1
            outputs=[]
            notebook_support.SINK=outputs
            buffer=io.StringIO()
            with contextlib.redirect_stdout(buffer):
                exec(compile(''.join(cell['source']),f'Final_Analysis.ipynb cell {count}','exec'),namespace)
            if buffer.getvalue():outputs.insert(0,{'output_type':'stream','name':'stdout','text':buffer.getvalue()})
            cell['execution_count']=count
            cell['outputs']=outputs
        notebook['metadata']['execution']={'runner':'execute_notebook.py','code_cells':count,'errors':0,
            'seconds':round(time.monotonic()-started,2),'retrained_models':False}
        path.write_text(json.dumps(notebook,indent=1)+'\n')
    finally:
        notebook_support.SINK=None
        os.chdir(old_cwd)
    print(f'Executed {count} code cells with no errors; saved actual tables and chart outputs.')

if __name__=='__main__':main()
