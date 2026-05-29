from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class WorkforceProblem:
    requirements: List[int]
    holding_cost: int
    hire_fixed: int
    hire_variable: int
    initial_state: int

    @property
    def weeks(self) -> int:
        return len(self.requirements)

    @property
    def max_workforce(self) -> int:
        return max(self.requirements)

    def feasible_states(self) -> List[int]:
        return list(range(0, self.max_workforce + 1))

    def feasible_decisions(self, week_index: int) -> List[int]:
        required = self.requirements[week_index]
        return list(range(required, self.max_workforce + 1))

    def hiring_cost(self, current: int, target: int) -> int:
        if target <= current:
            return 0
        return self.hire_fixed + self.hire_variable * (target - current)

    def surplus_cost(self, target: int, week_index: int) -> int:
        required = self.requirements[week_index]
        return self.holding_cost * (target - required)


@dataclass
class StageResult:
    week: int
    requirement: int
    transition_costs: Dict[int, Dict[int, int]]
    optimal_decision: Dict[int, int]
    cost_to_go: Dict[int, int]


@dataclass
class PlanRow:
    week: int
    requirement: int
    x_start: int
    x_target: int
    hires: int
    fires: int
    surplus: int
    stage_cost: int
    cumulative_cost: int


class WorkforceDPSolver:
    def __init__(self, problem: WorkforceProblem) -> None:
        self.problem = problem
        self._stages: List[StageResult] = []

    def solve(self) -> List[StageResult]:
        states = self.problem.feasible_states()
        future_cost = {state: 0 for state in states}
        stages_reversed: List[StageResult] = []

        for week_index in reversed(range(self.problem.weeks)):
            requirement = self.problem.requirements[week_index]
            decisions = self.problem.feasible_decisions(week_index)
            transition_costs: Dict[int, Dict[int, int]] = {state: {} for state in states}
            optimal_decision: Dict[int, int] = {}
            cost_to_go: Dict[int, int] = {}

            for state in states:
                best_cost: int | None = None
                best_decision: int | None = None
                for decision in decisions:
                    hire_cost = self.problem.hiring_cost(state, decision)
                    surplus_cost = self.problem.surplus_cost(decision, week_index)
                    total_cost = hire_cost + surplus_cost + future_cost[decision]
                    transition_costs[state][decision] = total_cost
                    if best_cost is None or total_cost < best_cost:
                        best_cost = total_cost
                        best_decision = decision

                if best_cost is None or best_decision is None:
                    raise ValueError("No feasible decision found for state.")

                optimal_decision[state] = best_decision
                cost_to_go[state] = best_cost

            stages_reversed.append(
                StageResult(
                    week=week_index + 1,
                    requirement=requirement,
                    transition_costs=transition_costs,
                    optimal_decision=optimal_decision,
                    cost_to_go=cost_to_go,
                )
            )
            future_cost = cost_to_go

        self._stages = list(reversed(stages_reversed))
        return self._stages

    def build_plan(self) -> List[PlanRow]:
        if not self._stages:
            self.solve()

        plan: List[PlanRow] = []
        current = self.problem.initial_state
        cumulative = 0

        for stage in self._stages:
            target = stage.optimal_decision[current]
            hires = max(0, target - current)
            fires = max(0, current - target)
            surplus = target - stage.requirement
            stage_cost = self.problem.hiring_cost(current, target) + self.problem.surplus_cost(
                target, stage.week - 1
            )
            cumulative += stage_cost
            plan.append(
                PlanRow(
                    week=stage.week,
                    requirement=stage.requirement,
                    x_start=current,
                    x_target=target,
                    hires=hires,
                    fires=fires,
                    surplus=surplus,
                    stage_cost=stage_cost,
                    cumulative_cost=cumulative,
                )
            )
            current = target

        return plan


class TableFormatter:
    def __init__(self, col_width: int = 10) -> None:
        self.col_width = col_width

    def _cell(self, value: str) -> str:
        return value.rjust(self.col_width)

    def format_table(self, headers: List[str], rows: List[List[str]]) -> str:
        line = "".join(self._cell(h) for h in headers)
        sep = "-" * len(line)
        body = "\n".join("".join(self._cell(cell) for cell in row) for row in rows)
        return f"{line}\n{sep}\n{body}"

    def format_matrix(self, row_labels: List[str], col_labels: List[str], data: List[List[str]]) -> str:
        headers = ["x\\dec"] + col_labels
        rows = [[row_labels[i]] + data[i] for i in range(len(row_labels))]
        return self.format_table(headers, rows)


class SolutionReporter:
    def __init__(self, problem: WorkforceProblem, stages: List[StageResult], plan: List[PlanRow]) -> None:
        self.problem = problem
        self.stages = stages
        self.plan = plan
        self.formatter = TableFormatter(col_width=12)

    def _print_block(self, text: str) -> None:
        for line in text.splitlines():
            print(line)

    def print_stage_details(self) -> None:
        states = [str(state) for state in self.problem.feasible_states()]

        for stage in self.stages:
            decisions = [str(dec) for dec in self.problem.feasible_decisions(stage.week - 1)]
            matrix = []
            for state in self.problem.feasible_states():
                row = [str(stage.transition_costs[state][decision]) for decision in self.problem.feasible_decisions(stage.week - 1)]
                matrix.append(row)

            print(f"\nETAPA {stage.week} (Semana {stage.week}, requisito b{stage.week}={stage.requirement})")
            print("Matriz de transiciones (costo total = contratar + excedente + costo futuro):")
            self._print_block(self.formatter.format_matrix(states, decisions, matrix))
            print()

            decision_rows = []
            for state in self.problem.feasible_states():
                decision_rows.append(
                    [str(state), str(stage.optimal_decision[state]), str(stage.cost_to_go[state])]
                )

            print("Decisiones optimas y costos acumulados f_i(x):")
            self._print_block(self.formatter.format_table(["x", "x*", "f_i(x)"], decision_rows))

    def print_plan_summary(self) -> None:
        rows = []
        for row in self.plan:
            rows.append(
                [
                    str(row.week),
                    str(row.requirement),
                    str(row.x_start),
                    str(row.x_target),
                    str(row.hires),
                    str(row.fires),
                    str(row.surplus),
                    str(row.stage_cost),
                    str(row.cumulative_cost),
                ]
            )

        print("\nPLAN OPTIMO SEMANA A SEMANA:")
        self._print_block(
            self.formatter.format_table(
                [
                    "Semana",
                    "Req",
                    "x_ini",
                    "x_dec",
                    "Contrata",
                    "Despide",
                    "Exced",
                    "Costo",
                    "Acum",
                ],
                rows,
            )
        )
        print(f"\nCosto total minimo: {self.plan[-1].cumulative_cost}")


def main() -> None:
    problem = WorkforceProblem(
        requirements=[5, 7, 8, 4, 6],
        holding_cost=300,
        hire_fixed=400,
        hire_variable=200,
        initial_state=0,
    )

    solver = WorkforceDPSolver(problem)
    stages = solver.solve()
    plan = solver.build_plan()

    reporter = SolutionReporter(problem, stages, plan)
    reporter.print_stage_details()
    reporter.print_plan_summary()


if __name__ == "__main__":
    main()
