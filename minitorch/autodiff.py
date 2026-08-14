from dataclasses import dataclass
from typing import Any, Iterable, List, Tuple

from typing_extensions import Protocol

# ## Task 1.1
# Central Difference calculation


def central_difference(f: Any, *vals: Any, arg: int = 0, epsilon: float = 1e-6) -> Any:
    r"""
    Computes an approximation to the derivative of `f` with respect to one arg.

    See :doc:`derivative` or https://en.wikipedia.org/wiki/Finite_difference for more details.

    Args:
        f : arbitrary function from n-scalar args to one value
        *vals : n-float values $x_0 \ldots x_{n-1}$
        arg : the number $i$ of the arg to compute the derivative
        epsilon : a small constant

    Returns:
        An approximation of $f'_i(x_0, \ldots, x_{n-1})$
    """
    # TODO: Implement for Task 1.1.
    vals_eps_plus = list(vals)
    vals_eps_minus = list(vals)
    vals_eps_plus[arg]+= epsilon
    vals_eps_minus[arg]-= epsilon
    return (f(*vals_eps_plus) - f(*vals_eps_minus)) / (2*epsilon)

variable_count = 1


class Variable(Protocol):
    def accumulate_derivative(self, x: Any) -> None:
        pass

    @property
    def unique_id(self) -> int:
        pass

    def is_leaf(self) -> bool:
        pass

    def is_constant(self) -> bool:
        pass

    @property
    def parents(self) -> Iterable["Variable"]:
        pass

    def chain_rule(self, d_output: Any) -> Iterable[Tuple["Variable", Any]]:
        pass


def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    Computes the topological order of the computation graph.

    Args:
        variable: The right-most variable

    Returns:
        Non-constant Variables in topological order starting from the right.
    """
    # TODO: Implement for Task 1.4.
    L = []
    processed = set()
    def visit(node: Variable):
        if node.is_constant():
            return None
        if node.unique_id in processed:
            return None
        processed.add(node.unique_id)

        for parent in node.parents:
            visit(parent)
        L.append(node)

    visit(variable)
    return reversed(L)



def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Runs backpropagation on the computation graph in order to
    compute derivatives for the leave nodes.

    Args:
        variable: The right-most variable
        deriv  : Its derivative that we want to propagate backward to the leaves.

    No return. Should write to its results to the derivative values of each leaf through `accumulate_derivative`.
    """
    # TODO: Implement for Task 1.4.
    sorted_graph = topological_sort(variable)
    derivatives = {}
    derivatives[variable.unique_id] = deriv
    for node in sorted_graph:
        d_out = derivatives[node.unique_id]
        if node.is_leaf():
            node.accumulate_derivative(d_out)
        else:
            step = node.chain_rule(d_out)
            for prev_variable, prev_deriv in step:
                if prev_variable.unique_id in derivatives.keys():
                    derivatives[prev_variable.unique_id] += prev_deriv
                else:
                    derivatives[prev_variable.unique_id] = prev_deriv

@dataclass
class Context:
    """
    Context class is used by `Function` to store information during the forward pass.
    """

    no_grad: bool = False
    saved_values: Tuple[Any, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        "Store the given `values` if they need to be used during backpropagation."
        if self.no_grad:
            return
        self.saved_values = values

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        return self.saved_values
