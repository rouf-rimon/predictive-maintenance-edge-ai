# Contributing

Thanks for your interest. This is a portfolio / learning project; issues and small, focused pull requests are welcome.

## Before you start

- Search existing issues first, and open an issue for larger changes so the approach can be agreed.
- Keep claims honest: distinguish simulated, host-tested and hardware-measured results. All current results are synthetic; do not present them as real bearing data.
- Never commit secrets, tokens or personal data. If you contribute real sensor data, state its source, licence and recording conditions.

## Local checks

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

CI runs the host tests on every push and pull request. Hardware changes should state clearly what was and was not tested on a real rig.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Make one logical change per pull request, with tests where practical.
3. Update the README / docs if behaviour, features or results change.
4. Describe the change, the test command you ran and its result in the PR description.

## Licence

By contributing, you agree that your contribution is licensed under the MIT Licence (see `LICENSE`).
