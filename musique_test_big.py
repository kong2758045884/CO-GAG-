import os
import json
import argparse
import torch
import numpy as np
import transformers

from graphs.contriever_graph import LLaMAContrieverGraph, ContrieverGraph
from agents.llama_agent import LLaMAagent
from agents.parent_agent import GPTagent
from utils.utils import Logger


# =========================
# In-code run controls
# =========================
RUN_N = 5          # default number of examples to run; int like 5/20/200 or "all"
SEED = 42          # fixed seed for reproducibility
# =========================

log_path = "MusiqueTestGPTmini"
# musique | hotpotqa
task_name = "musique"
topk_episodic = 2

graph_model, qa_model = "gpt-4o-mini", "gpt-4o-mini"
log = Logger(log_path)


def run(num_override=None):
    """
    num_override: None -> use RUN_N
                 int/str -> override RUN_N; supports "all"
    """
    tasks = get_data(task_name, num_override)
    agent_items, agent_qa, graph = load_setup(graph_model, qa_model)

    trueP, pred_len, true_len, EM = [], [], [], []

    for task in tasks:
        graph.clear()

        # build/update memory graph from paragraphs
        for text in task["paragraphs"]:
            triplets, episodic = graph.update_without_retrieve(text["paragraph_text"], [], log)

        question = task["question"]
        log("-" * 15)
        log("QUESTION: " + str(question))

        # entity extraction
        items = agent_items.item_processing_scores_qa(question)[0]
        if not isinstance(items, dict):
            true_answer = task["answer"].strip('''. \n'"?''').lower().split()
            trueP.append(0)
            pred_len.append(0)
            true_len.append(len(true_answer))
            EM.append(False)
            log("INCORRECT FORMAT OF ITEMS: " + str(items))
            continue

        log("CRUCIAL ITEMS: " + str(items))

        # retrieve subgraph + episodic
        subgraph, episodic = graph.retrieve(items, question, [], topk_episodic)
        log("ASSOCIATED SUBGRAPH: " + str(subgraph))
        log("EPISODIC MEMORY: " + str(episodic))

        # answer
        answer = get_answer(agent_qa, question, subgraph, episodic)
        log("AGENT ANSWER: " + str(answer))
        log("TRUE ANSWER: " + str(task["answer"]))

        compute_and_print_metrics(answer, task, trueP, true_len, pred_len, EM)
        log("=" * 56 + "\n")


def get_data(task_name, num_override=None):
    """
    Load dataset and return a subset.
    Priority: command-line num_override > RUN_N
    """
    if task_name == "musique":
        with open('qa_data/musique_ans_v1.0_dev.jsonl', 'r', encoding='utf-8') as json_file:
            json_list = list(json_file)

        tasks = []
        for json_str in json_list:
            result = json.loads(json_str)
            tasks.append(result)

    elif task_name == "hotpotqa":
        with open('qa_data/hotpot_dev_distractor_v1.json', 'r', encoding='utf-8') as inp:
            data = json.load(inp)
        tasks = [" ".join(task["context"][-1]) for task in data]

    else:
        raise ValueError(f"Unknown task_name: {task_name}")

    # choose run count
    run_n = RUN_N if num_override is None else num_override

    # allow "all"
    if isinstance(run_n, str) and run_n.lower() == "all":
        return tasks

    # otherwise parse int
    n = int(run_n)
    ids = np.random.RandomState(seed=SEED).permutation(len(tasks))[:n]
    tasks = [tasks[i] for i in ids]
    return tasks


def get_answer(agent, question, subgraph, episodic):
    prompt = f'''Your task is answer the following question: "{question}"

    Relevant facts from your memory: {subgraph}

    Relevant texts from your memory: {episodic}

    Answer the question "{question}" with Chain of Thoughts in the following format:
    "CoT: your chain of thoughts
    Direct answer: your direct answer to the question"
    Direct answer must be concrete and must not contain alternatives, descriptions or reasoning.
    Write "Unknown" if you have doubts.
    Do not write anything except answer in the given format.

    Your answer: '''
    return agent.generate(prompt)[0]


def compute_and_print_metrics(answer, task, trueP, true_len, pred_len, EM):
    answer = answer.split("Direct answer:")[-1].strip('''. \n`'"?''').lower().split()
    answer = [el.strip('''. \n'`"?''') for el in answer]

    true_answer = task["answer"].strip('''. \n'`"?''').lower().split()
    true_answer = [el.strip('''. \n'`"?''') for el in true_answer]

    true_P = len({word for word in answer if word in true_answer})
    trueP.append(true_P)
    pred_len.append(len(answer))
    true_len.append(len(true_answer))
    EM.append(answer == true_answer)

    prec = np.sum(trueP) / max(np.sum(pred_len), 1)
    rec = np.sum(trueP) / max(np.sum(true_len), 1)
    f1 = 2 * prec * rec / max((prec + rec), 1e-12)
    em = np.mean(EM)
    log(f"F1: {f1}, RECALL: {rec}, PRECISION: {prec}, EXACT MATCH: {em}")


def load_setup(graph_model, qa_model):
    # device auto-select
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # API key from env (GPTagent/parent_agent.py will read OPENAI_BASE_URL itself)
    api_key = os.environ.get("OPENAI_API_KEY")

    pipeline = None
    if "llama" in graph_model or "llama" in qa_model:
        pipeline = transformers.pipeline(
            "text-generation",
            model="Undi95/Meta-Llama-3-70B-Instruct-hf",
            model_kwargs={"torch_dtype": torch.bfloat16},
            device_map="auto"
        )

    # graph + item agent
    if "llama" in graph_model:
        graph = LLaMAContrieverGraph("", "You are a helpful assistant", "", pipeline, device)
        agent_items = LLaMAagent("You are a helpful assistant", pipeline)
    else:
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Run `setx OPENAI_API_KEY \"...\"` and restart the terminal."
            )
        graph = ContrieverGraph(graph_model, "You are a helpful assistant", api_key, device)
        agent_items = GPTagent(graph_model, "You are a helpful assistant", api_key)

    # QA agent
    if "llama" in qa_model:
        agent_qa = LLaMAagent("You are a helpful assistant", pipeline)
    else:
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Run `setx OPENAI_API_KEY \"...\"` and restart the terminal."
            )
        # IMPORTANT: use qa_model (bugfix compared to original)
        agent_qa = GPTagent(qa_model, "You are a helpful assistant", api_key)

    return agent_items, agent_qa, graph


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--num",
        default=None,
        help='Override RUN_N: integer like 5/50/200, or "all" for full dataset.'
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # if user passed --num, override; else use RUN_N
    run(args.num)
