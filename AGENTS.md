# JAX Genetics course conventions

- The learner writes the model implementations. Keep future exercises unsolved unless explicitly asked to implement them.
- Put reusable simulators, estimators, algorithms, and prediction functions in the relevant `src/jax_genetics/<phase>/<topic>.py` module. Extend or reuse earlier models rather than duplicating them.
- Numbered `lessons/<phase>/*.py` files are ordinary Python experiment scripts, not notebooks. They hold the short theory, exercise brief, parameters, `main()` driver, visualizations, and observations. Call the library functions rather than defining model algorithms in these scripts.
- Keep unfinished starter functions explicit with `NotImplementedError` and concise input/output contracts. Leave experiment tasks as clear TODOs when appropriate. Adapt the starter APIs as the learner reaches each lesson.
- Use JAX and explicit random keys where appropriate. Keep tests for completed models separate from the experiment scripts.
- Run `uv sync --locked`, `uv run pytest`, and `uv run ruff check src lessons tests`; run completed experiments with `uv run python <lesson-path>`.
