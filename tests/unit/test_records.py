import math
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from matrix.ids import content_hash, validate_digest
from matrix.records import (
    AgentSpec,
    EndReason,
    EpisodeSpec,
    ErrorCause,
    Outcome,
    Phase,
    Record,
    Reward,
    Span,
    Timing,
    Usage,
)

GRADER = content_hash({"grader": "check-v1"})
SCENARIO = content_hash({"scenario": "hello"})
START = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)


def make_spec(**overrides: object) -> EpisodeSpec:
    fields: dict[str, object] = {
        "scenario": SCENARIO,
        "agent": AgentSpec(name="noop"),
        "attempt": 1,
    }
    fields.update(overrides)
    return EpisodeSpec.model_validate(fields)


def make_timing() -> Timing:
    return Timing(started_at=START, finished_at=START + timedelta(seconds=5))


class TestReward:
    def test_accepts_ints_and_floats(self) -> None:
        reward = Reward(values={"correctness": 1, "style": 0.5}, grader=GRADER)
        assert reward.values == {"correctness": 1.0, "style": 0.5}

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, "1"])
    def test_rejects_non_finite_or_non_numeric_values(self, value: object) -> None:
        with pytest.raises(ValidationError):
            Reward.model_validate({"values": {"correctness": value}, "grader": GRADER})

    def test_rejects_empty_values(self) -> None:
        with pytest.raises(ValidationError):
            Reward(values={}, grader=GRADER)

    def test_rejects_empty_names(self) -> None:
        with pytest.raises(ValidationError):
            Reward(values={"": 1.0}, grader=GRADER)

    def test_requires_a_valid_grader_digest(self) -> None:
        with pytest.raises(ValidationError):
            Reward(values={"correctness": 1.0}, grader="check-v1")

    def test_is_immutable(self) -> None:
        reward = Reward(values={"correctness": 1.0}, grader=GRADER)
        with pytest.raises(ValidationError):
            setattr(reward, "grader", SCENARIO)  # noqa: B010 - bypass static checks


class TestOutcome:
    def test_error_with_cause_and_code(self) -> None:
        outcome = Outcome(
            status="error", cause=ErrorCause.INFRA, code="sandbox.start_timeout"
        )
        assert outcome.code == "sandbox.start_timeout"

    @pytest.mark.parametrize(
        "details",
        [{}, {"cause": "infra"}, {"code": "sandbox.start_timeout"}],
    )
    def test_error_needs_a_cause_and_a_code(self, details: dict[str, str]) -> None:
        with pytest.raises(ValidationError, match="needs a cause and a code"):
            Outcome.model_validate({"status": "error", **details})

    @pytest.mark.parametrize(
        "details",
        [{"cause": "infra"}, {"code": "sandbox.start_timeout"}],
    )
    @pytest.mark.parametrize("status", ["passed", "failed"])
    def test_graded_outcomes_cant_have_error_details(
        self, status: str, details: dict[str, str]
    ) -> None:
        with pytest.raises(ValidationError, match="can't have error details"):
            Outcome.model_validate({"status": status, "ended": "completed", **details})

    @pytest.mark.parametrize("status", ["passed", "failed"])
    def test_graded_outcomes_need_an_end_reason(self, status: str) -> None:
        with pytest.raises(ValidationError, match="needs an end reason"):
            Outcome.model_validate({"status": status})

    @pytest.mark.parametrize("ended", list(EndReason))
    def test_every_end_reason_is_graded(self, ended: EndReason) -> None:
        # Running out of time, crashing or refusing is the agent's own result.
        outcome = Outcome(status="failed", ended=ended)
        assert outcome.ended is ended

    def test_error_can_record_how_the_agent_ended(self) -> None:
        # The agent finished, then grading broke: the episode is still ungraded.
        outcome = Outcome(
            status="error",
            ended=EndReason.COMPLETED,
            cause=ErrorCause.SCENARIO,
            code="grader.timeout",
        )
        assert outcome.ended is EndReason.COMPLETED

    def test_config_errors_are_a_cause(self) -> None:
        outcome = Outcome(
            status="error", cause=ErrorCause.CONFIG, code="provider.auth_failed"
        )
        assert outcome.cause is ErrorCause.CONFIG

    def test_agent_is_not_an_error_cause(self) -> None:
        with pytest.raises(ValidationError):
            Outcome.model_validate(
                {"status": "error", "cause": "agent", "code": "agent.crashed"}
            )

    @pytest.mark.parametrize(
        "code", ["SandboxStartTimeout", "sandbox..timeout", "sandbox.", "1sandbox"]
    )
    def test_codes_are_dotted_lowercase_identifiers(self, code: str) -> None:
        with pytest.raises(ValidationError):
            Outcome(status="error", cause=ErrorCause.INFRA, code=code)

    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Outcome.model_validate(
                {"status": "passed", "ended": "completed", "timed_out": True}
            )


class TestEpisodeSpec:
    def test_id_is_a_digest(self) -> None:
        assert validate_digest(make_spec().id)

    def test_same_spec_gives_same_id(self) -> None:
        one = make_spec(agent=AgentSpec(name="loop", options={"a": 1, "b": 2}))
        two = make_spec(agent=AgentSpec(name="loop", options={"b": 2, "a": 1}))
        assert one.id == two.id

    def test_attempt_changes_id(self) -> None:
        assert make_spec(attempt=1).id != make_spec(attempt=2).id

    def test_agent_changes_id(self) -> None:
        loop = make_spec(agent=AgentSpec(name="loop", model="model-a"))
        other = make_spec(agent=AgentSpec(name="loop", model="model-b"))
        assert loop.id != other.id

    def test_attempts_start_at_one(self) -> None:
        with pytest.raises(ValidationError):
            make_spec(attempt=0)


class TestTiming:
    def test_rejects_finishing_before_start(self) -> None:
        with pytest.raises(ValidationError, match="before"):
            Timing(started_at=START, finished_at=START - timedelta(seconds=1))

    def test_requires_timezone_aware_times(self) -> None:
        with pytest.raises(ValidationError):
            Timing(started_at=datetime(2026, 12, 6), finished_at=START)

    def test_phases_record_where_time_went(self) -> None:
        def at(seconds: int) -> datetime:
            return START + timedelta(seconds=seconds)

        timing = Timing(
            started_at=START,
            finished_at=at(60),
            phases={
                Phase.SANDBOX: Span(started_at=START, finished_at=at(10)),
                Phase.AGENT: Span(started_at=at(10), finished_at=at(50)),
                Phase.GRADING: Span(started_at=at(50), finished_at=at(60)),
            },
        )
        assert timing.duration == timedelta(seconds=60)
        assert timing.phases[Phase.AGENT].duration == timedelta(seconds=40)

    def test_phases_are_optional(self) -> None:
        # An episode that failed while starting its sandbox has no later phases.
        timing = Timing(
            started_at=START,
            finished_at=START + timedelta(seconds=3),
            phases={Phase.SANDBOX: Span(started_at=START, finished_at=START)},
        )
        assert set(timing.phases) == {Phase.SANDBOX}

    def test_phases_must_fall_within_the_episode(self) -> None:
        with pytest.raises(ValidationError, match="outside the episode"):
            Timing(
                started_at=START,
                finished_at=START + timedelta(seconds=5),
                phases={
                    Phase.AGENT: Span(
                        started_at=START, finished_at=START + timedelta(seconds=9)
                    )
                },
            )

    def test_unknown_phases_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Timing.model_validate(
                {
                    "started_at": START,
                    "finished_at": START,
                    "phases": {"warmup": {"started_at": START, "finished_at": START}},
                }
            )


class TestUsage:
    def test_rejects_negative_counts(self) -> None:
        with pytest.raises(ValidationError):
            Usage(input_tokens=-1)

    def test_rejects_negative_cost(self) -> None:
        with pytest.raises(ValidationError):
            Usage(cost_usd=-0.01)

    def test_input_parts_add_up_to_the_total(self) -> None:
        # input_tokens excludes the cache, so the three parts never overlap.
        usage = Usage(input_tokens=100, cache_read_tokens=900, cache_write_tokens=50)
        assert usage.total_input_tokens == 1050


class TestRecord:
    def test_graded_record_round_trips_through_json(self) -> None:
        record = Record(
            spec=make_spec(agent=AgentSpec(name="claude-code", model="model-a")),
            agent_version="2.1.0",
            outcome=Outcome(status="passed", ended=EndReason.COMPLETED),
            reward=Reward(values={"correctness": 1.0}, grader=GRADER),
            usage=Usage(model_calls=3, input_tokens=100, output_tokens=20),
            timing=make_timing(),
        )
        assert Record.model_validate_json(record.model_dump_json()) == record

    def test_agent_version_is_not_part_of_the_episode_id(self) -> None:
        # The spec says what was asked for; the version says what actually ran.
        spec = make_spec()
        one = Record(
            spec=spec,
            agent_version="1.0.0",
            outcome=Outcome(status="failed", ended=EndReason.TIMEOUT),
            reward=Reward(values={"correctness": 0.0}, grader=GRADER),
            timing=make_timing(),
        )
        assert one.spec.id == spec.id

    def test_graded_outcome_needs_a_reward(self) -> None:
        with pytest.raises(ValidationError, match="needs a reward"):
            Record(
                spec=make_spec(),
                outcome=Outcome(status="failed", ended=EndReason.TIMEOUT),
                reward=None,
                timing=make_timing(),
            )

    def test_error_outcome_cant_have_a_reward(self) -> None:
        with pytest.raises(ValidationError, match="can't have a reward"):
            Record(
                spec=make_spec(),
                outcome=Outcome(
                    status="error", cause=ErrorCause.INFRA, code="provider.unavailable"
                ),
                reward=Reward(values={"correctness": 0.0}, grader=GRADER),
                timing=make_timing(),
            )

    def test_error_record_has_no_reward(self) -> None:
        record = Record(
            spec=make_spec(),
            outcome=Outcome(
                status="error", cause=ErrorCause.SCENARIO, code="grader.no_reward"
            ),
            reward=None,
            timing=make_timing(),
        )
        assert record.reward is None
