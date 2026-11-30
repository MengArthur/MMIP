"""Runs all of HW09 without the notebook:  python HW09_main.py [--parts 1 2 3] [--ui]
Needs GEMINI_API_KEY in the environment and a GPU for Qwen3-4B / Whisper (CPU works but is slow)."""
import argparse

from Code import hw1, hw2, hw3, report
from Code.cache import Cache
from Code.llm import GeminiLLM, QwenLLM

ap = argparse.ArgumentParser()
ap.add_argument("--parts", nargs="*", type=int, default=[1, 2, 3])
ap.add_argument('--ui', action='store_true')
a = ap.parse_args()

report.demo_functions()
gemini = GeminiLLM(cache=Cache('llm_gemini'))
if 1 in a.parts:
    hw1.basic(gemini)
    qwen = QwenLLM(cache=Cache('llm_qwen'))
    print(hw1.six_tests(hw1.advanced({'gemini': gemini, 'qwen': qwen})).to_string())
    qwen.unload()
if 2 in a.parts:
    print('stitching', hw2.stitching(gemini)['checks'])
    print('photo', hw2.photo(gemini)['checks'])
    print(hw2.cache_experiment(lambda c: GeminiLLM(cache=c))[0].to_string())
    hw2.voice_conversation(gemini)
if 3 in a.parts:
    traces = {k: hw3.run_task(gemini, k) for k in hw3.PROBE_TASKS}
    print(hw3.decision_summary(traces).to_string())
if a.ui:
    from Code.ui import build_app
    build_app({'Gemini': lambda: gemini, 'Qwen3-4B': lambda: QwenLLM(cache=Cache('llm_qwen'))}).launch()
