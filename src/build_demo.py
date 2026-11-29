"""Build the offline synthetic demonstration from the packaged, validated outputs."""
import json
from results import ROOT
from explanations import validate_saved_synthetic


def build_demo():
    """Build the offline synthetic demonstration and return its HTML path.

    Validate saved responses, combine the template with packaged synthetic
    outputs, and write one self-contained file. The page replays saved model
    and explanation outputs; opening it does not run inference or contact ChatGPT.
    """
    validate_saved_synthetic()
    read=lambda name:json.loads((ROOT/'evidence'/name).read_text())
    payload=dict(predictions=read('synthetic_prediction_packets.json'),
                 inputs=read('synthetic_inputs.json'),responses=read('synthetic_responses.json'),
                 instructions=(ROOT/'evidence/synthetic_prompt.txt').read_text().split('\nINPUT\n',1)[0],
                 responseStatus='Saved synthetic integration batch: structured checks passed; assistant fidelity review only. No author or independent clinical review of this batch.')
    # Escape markup delimiters before embedding JSON in the self-contained HTML page.
    script='window.DEMO_DATA = '+json.dumps(payload,allow_nan=False).replace('<','\\u003c')+';'
    template=(ROOT/'app/index.template.html').read_text()
    assert '<script src="demo-data.js"></script>' in template
    html=template.replace('<script src="demo-data.js"></script>','<script>'+script+'</script>')
    path=ROOT/'outputs/Synthetic_Demo.html'
    path.write_text(html)
    return path

if __name__=='__main__':print(build_demo())
