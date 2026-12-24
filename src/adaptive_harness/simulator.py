import json
import math
import random
from dataclasses import dataclass

from .adapters import InferenceError, InferenceResult
from .compiler import compile_prompt
from .task import Task
from .text import approx_tokens, stable_seed

DEFAULT_MIX = {"analyze": 0.3, "implement": 0.25, "transform": 0.2, "explain": 0.15, "verify": 0.1}
DIFFICULTY_SCALE = {"analyze": 1.0, "implement": 1.15, "transform": 0.65, "explain": 0.75, "verify": 0.9}
HIDDEN_FACT_RATE = {"analyze": 0.45, "implement": 0.2, "transform": 0.05, "explain": 0.1, "verify": 0.5}
TEMPLATE_EFFECT = {
    "direct": {"transform": 0.06, "explain": 0.05},
    "structured": {"analyze": 0.08, "implement": 0.1, "verify": 0.07},
    "reflect": {"analyze": 0.06, "implement": 0.07, "verify": 0.05},
}
OUTPUT_TOKENS = {"direct": 110, "structured": 300, "reflect": 340}
MISSING_FACT_FACTOR = 0.2
LOGIT_SLOPE = 6.0
LATENCY_SIGMA = 0.15
TOPICS = ("billing", "telemetry", "inventory", "routing", "consent", "imaging", "ledger", "sensor", "cohort", "dosage")
SUBJECTS = ("pipeline", "report", "migration", "schedule", "audit", "dashboard", "contract", "registry")
VERBS = {"analyze": "Analyze", "implement": "Implement", "transform": "Convert", "explain": "Explain", "verify": "Verify"}
METHODS = ("stratified", "windowed", "incremental", "bootstrapped", "partitioned")
CRITICAL_RATE = 0.15
SHARED_ERROR_RATE = 0.3
DOMAINS = ("scientific", "mathematical", "biomedical", "security")
FILLER = (
    "The {topic} team met to review open items.",
    "Several stakeholders asked for a clearer {subject} overview.",
    "Background material on the {topic} program is attached.",
    "Earlier drafts of the {subject} were circulated internally.",
    "The {topic} {subject} has a long revision history.",
    "General notes from the planning session follow.",
    "Formatting conventions follow the standard style guide.",
    "Questions about scope were deferred to the next meeting.",
)


@dataclass(frozen=True)
class Truth:
    answer: str
    difficulty: float
    key_fact: str
    category: str


class VirtualClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class SimulatedWorld:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.truth = {}
        self.skill_shift = {}
        self.error_shift = {}
        self.latency_factor = {}

    def generate(self, index: int, mix=None, verifiable: bool = True) -> Task:
        mix = mix or DEFAULT_MIX
        rng = random.Random(stable_seed(self.seed, "task", index))
        category = rng.choices(list(mix), weights=list(mix.values()))[0]
        difficulty = min(0.98, rng.betavariate(2.2, 2.2) * DIFFICULTY_SCALE[category])
        topic, subject = rng.choice(TOPICS), rng.choice(SUBJECTS)
        answer = f"ANS-{rng.getrandbits(32):08x}"
        if rng.random() < HIDDEN_FACT_RATE[category]:
            key_fact = f"Remember the marker phrase {rng.choice(METHODS)}-{rng.choice(METHODS)} for later."
        elif rng.random() < 0.5:
            key_fact = f"The calibrated threshold for the {topic} batch is {rng.randint(10, 999)} units."
        else:
            key_fact = f"The {topic} {subject} relies on the {rng.choice(METHODS)} procedure."
        sentences = [rng.choice(FILLER).format(topic=rng.choice(TOPICS), subject=rng.choice(SUBJECTS)) for _ in range(rng.randint(6, 36))]
        sentences.insert(rng.randrange(len(sentences) + 1), key_fact)
        task_id = f"sim-{self.seed}-{index}"
        self.truth[task_id] = Truth(answer, difficulty, key_fact, category)
        return Task(
            task_id=task_id,
            objective=f"{VERBS[category]} the {topic} {subject} and return its result code.",
            category=category,
            domain=rng.choice(DOMAINS) if rng.random() < CRITICAL_RATE else "general",
            constraints=("Return the result code exactly as issued.",),
            context=(" ".join(sentences),),
            acceptance={"type": "contains_all", "terms": [answer]} if verifiable else None,
            difficulty_hint=round(min(1.0, max(0.0, difficulty + random.Random(stable_seed(self.seed, "hint", index)).gauss(0.0, 0.08))), 3),
        )

    def success_probability(self, task_id, arm, spec, prompt_text) -> float:
        truth = self.truth[task_id]
        skill = spec.simulation["skill"] + self.skill_shift.get(spec.name, 0.0) + TEMPLATE_EFFECT[arm.template].get(truth.category, 0.0)
        probability = 1.0 / (1.0 + math.exp(-LOGIT_SLOPE * (skill - truth.difficulty)))
        return probability if truth.key_fact in prompt_text else probability * MISSING_FACT_FACTOR

    def error_rate(self, spec) -> float:
        return min(1.0, spec.simulation["error_rate"] + self.error_shift.get(spec.name, 0.0))

    def output_tokens(self, task_id, arm) -> int:
        return min(arm.max_output_tokens, int(OUTPUT_TOKENS[arm.template] * (0.6 + self.truth[task_id].difficulty)))

    @staticmethod
    def latency_ms(spec, tokens_in, tokens_out) -> float:
        sim = spec.simulation
        return sim["latency_ms_base"] + tokens_in * sim["prefill_ms_per_token"] + tokens_out * 1000.0 / sim["tokens_per_s"]

    def wrong_answer(self, task_id: str, arm_id: str, attempt: int) -> str:
        shared = random.Random(stable_seed(self.seed, "error", task_id, arm_id, attempt)).random() < SHARED_ERROR_RATE
        return f"WRONG-{stable_seed(task_id) if shared else stable_seed(task_id, arm_id, attempt):x}"

    def is_correct(self, task_id: str, output: str) -> bool:
        return self.truth[task_id].answer in output

    def episode_values(self, task, config, objective) -> dict:
        order, attempts, verifiable = config.recovery["prior_order"], 1 + config.recovery["max_retries"], task.acceptance is not None
        profile = {}
        for arm_id, arm in config.arms.items():
            spec, prompt = config.models[arm.model], compile_prompt(task, arm)
            text = "\n".join(message["content"] for message in prompt.messages)
            tokens_in, tokens_out = approx_tokens(text), self.output_tokens(task.task_id, arm)
            profile[arm_id] = (
                self.error_rate(spec), self.success_probability(task.task_id, arm, spec, text),
                (tokens_in, tokens_out, self.latency_ms(spec, tokens_in, tokens_out),
                 (tokens_in * spec.price_in_per_mtok + tokens_out * spec.price_out_per_mtok) / 1e6),
                (tokens_in, 0, spec.simulation["latency_ms_base"], tokens_in * spec.price_in_per_mtok / 1e6),
            )

        def total(left, right):
            return tuple(a + b for a, b in zip(left, right))

        def value(arm_id, tried, spent):
            error, success, done, failed = profile[arm_id]
            finished = total(spent, done)
            metrics = {"tokens_in": finished[0], "tokens_out": finished[1], "latency_ms": finished[2], "cost_usd": finished[3], "tool_calls": 0, "memory_mib_s": None}
            reward, quality = (1.0 - error) * success * objective.reward(1.0, metrics), (1.0 - error) * success
            tried = tried + (arm_id,)
            rest = [candidate for candidate in order if candidate not in tried]
            if len(tried) < attempts and rest:
                others = [candidate for candidate in rest if config.arms[candidate].model != config.arms[arm_id].model] or rest
                branches = [(error, value(others[0], tried, total(spent, failed)))]
                if verifiable:
                    branches.append(((1.0 - error) * (1.0 - success), value(rest[0], tried, finished)))
                for probability, (later_reward, later_quality) in branches:
                    reward, quality = reward + probability * later_reward, quality + probability * later_quality
            return reward, quality

        return {arm_id: value(arm_id, (), (0, 0, 0.0, 0.0)) for arm_id in config.arms}


class SimulatedAdapter:
    def __init__(self, world: SimulatedWorld, spec):
        self.world = world
        self.spec = spec

    def close(self) -> None:
        return

    def complete(self, request) -> InferenceResult:
        world, arm = self.world, request.arm
        if request.task_id not in world.truth:
            raise InferenceError("invalid_response", "the simulator only answers tasks that it generated", 0.0)
        rng = random.Random(stable_seed(world.seed, request.task_id, arm.arm_id, request.attempt_index))
        failure, success, noise = rng.random(), rng.random(), math.exp(rng.gauss(0.0, LATENCY_SIGMA))
        if failure < world.error_rate(self.spec):
            raise InferenceError("http_5xx", "simulated upstream failure", self.spec.simulation["latency_ms_base"] * noise)
        text = "\n".join(message.get("content") or "" for message in request.messages)
        tokens_in, tokens_out = approx_tokens(text), world.output_tokens(request.task_id, arm)
        correct = success < world.success_probability(request.task_id, arm, self.spec, text)
        answer = world.truth[request.task_id].answer if correct else world.wrong_answer(request.task_id, arm.arm_id, request.attempt_index)
        output = answer if arm.template == "direct" else json.dumps({"result": answer})
        latency = world.latency_ms(self.spec, tokens_in, tokens_out) * noise * world.latency_factor.get(self.spec.name, 1.0)
        return InferenceResult(output, tokens_in, tokens_out, latency, (), "simulated")
