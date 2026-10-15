# NoteVQA: Benchmarking VLMs on Real-Life Questions from Human Communities
<div align="center">

[![📝 arXiv](https://img.shields.io/badge/📝%20arXiv-NoteVQA-red)](https://arxiv.org/abs/2609.15695)
[![🤗 Dataset](https://img.shields.io/badge/🤗%20HuggingFace-NoteVQA-blue)](https://huggingface.co/datasets/AllSpark-Research/NoteVQA)

</div>

### Authors & Affiliations
**Authors**: Haonan Jiang, Guojian Zhan, Jiancong Xie, Shijun Wan, Dongiia Zhao, Cheng Chen, Yahui Liu, Chuan Mu  
**Affiliations**: AllSpark Team

## 📖 Abstract
Vision-language models (VLMs) increasingly power consumer-facing AI search, yet evaluating them on the diversity of everyday visual questions remains challenging. Existing benchmarks often target predefined capabilities, such as multi-hop retrieval or long-form synthesis, whereas users ask photo-grounded questions spanning a long tail of everyday scenarios. Despite advances in VLMs, users on Xiaohongshu, a mainstream Chinese image-sharing platform, continue to turn to other people for help with everyday visual questions. Motivated by this behaviour, we curate NoteVQA from these questions, yielding 252 items across 12 topical categories and 7 user intents. Each item includes a concise reference distilled from expert community responses and a human-audited interleaved reference answer that combines textual explanations with supporting visual evidence. We evaluate both short-answer correctness and interleaved-answer quality. To support the latter, we introduce AgenticInterleave, a single-agent ReAct framework for retrieval-supported answer generation, together with IVR-12, a 12-dimensional rubric for assessing the content, presentation, and image quality of interleaved references and model outputs. Across 9 frontier VLMs, the highest short-answer accuracy is 52.8\%, while adding agentic search to Qwen3.5-397B-A17B improves accuracy by only 2.0\%. For interleaved answers, the same model running AgenticInterleave scores 3.52 under IVR-12, compared with 4.65 for the human-audited references, with the largest gap in content quality. These results highlight the challenges that everyday visual questions pose for current VLMs in both answer accuracy and the quality of visually grounded explanations.


## 🛠️ Method
<div align="center">
  <img src="assets/teaser.png" alt="NoteVQA Teaser" width="90%" height="auto"/>
  <p><em>Figure 1: Overview of NoteVQA.</em></p>
</div>

<div align="center">
  <img src="assets/pipeline.png" alt="Dataset" width="90%" height="auto"/>
  <p><em>Figure 2: Data Curation Pipeline of NoteVQA.</em></p>
</div>

<div align="center">
  <img src="assets/dataset.png" alt="Dataset" width="90%" height="auto"/>
  <p><em>Figure 3: Dataset composition and representative examples from NoteVQA.</em></p>
</div>

## 📊 Results
<div align="center">
  <img src="assets/result.png" alt="Experimental Results" width="90%" height="auto"/>
</div>


### Quick start

```bash
# 1) AgenticInterleave main run
export SERPER_API_KEY=...                 # https://serper.dev (web & image search)
export QA_BASE_URL=http://localhost:8000/v1
export QA_MODEL=your-model
export EVAL_DATA_ROOT=/path/to/notevqa_eval_data
cd agentic_interleave
bash run_agentic_interleave.sh

# 2) IVR-12 scoring
cd ../ivr12
python ivr12_score.py --source gold       # score human-audited references
python ivr12_score.py --help              # full argument list
```

## 📄 Citation
```bibtex
@article{jiang2026notevqa,
  title={NoteVQA: Benchmarking VLMs on Real-Life Questions from Human Communities},
  author={Jiang, Haonan and Zhan, Guojian and Xie, Jiancong and Wan, Shijun and Zhao, Dongiia and Chen, Cheng and Liu, Yahui and Hu, Yao and Mu, Chuan},
  journal={arXiv preprint arXiv:2609.15695},
  year={2026}
}
```
