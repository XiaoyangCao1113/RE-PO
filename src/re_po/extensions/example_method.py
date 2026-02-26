from __future__ import annotations

from .registry import MethodContext, register_method


def build_example_method_trainer(context: MethodContext):
    """
    Extension template.

    Replace this function with your own loss/trainer implementation while keeping:
    - input dataset schema: prompt/chosen/rejected/annotator_id(optional)
    - output artifacts written by the training entrypoint
    """
    from trl import DPOTrainer

    training_args = context.build_dpo_args(context.cfg)
    return DPOTrainer(
        model=context.model,
        ref_model=context.ref_model,
        args=training_args,
        train_dataset=context.datasets["train"],
        eval_dataset=context.datasets["test"],
        tokenizer=context.tokenizer,
    )


def register_example_method() -> None:
    register_method("example_method", build_example_method_trainer)
