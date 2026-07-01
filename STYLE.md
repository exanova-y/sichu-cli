## Virtues
Be mutually exclusive, collectively exhaustive when creating directory structure or naming things if possible. Being precise and playful in spirit, such as rationality or Nicky Case-style naming conventions, is encouraged. Use modularity. Use existing frameworks that excellent researchers would use. Avoid overly corporate or fluffy libraries. However, libraries like scipy and numpy are encouraged. Be scrappy and the project can always be expanded later. Avoid overengineering.

observability: use weights and biases to track runs.

## Frameworks
When deciding which frameworks to use, compare its community size e.g. number of stars, how old it is, feature and cognitive + engineering complexity. Avoid overly corporate frameworks.

## Graphs
Be more creative than just matplotlib screenshots. 

## Pause
Pause after finishing a stage. Update the readme in fewest touches possible.

## Dependencies — use the package manager, never hand-edit (enforced)
Add dependencies with the tool, not by editing manifests by hand. This keeps the manifest and lockfile in sync and runs real resolution:
```
uv add <pkg>        # Python  — NOT editing [project.dependencies]
pnpm add <pkg>      # TS/JS   — NOT editing "dependencies" in package.json
```

This is enforced by a pre-commit hook (tools/check-deps.sh): a commit that edits a manifest's dependency section without the matching lockfile change is rejected. Install the hook once after cloning:

Images — commit them, examples are the point. Visual toys should ship with example output checked in (a examples/ dir, with the README embedding them). Don't make a visual toy and leave its pictures only in scratch/ — if you built something that draws, capture a few representative frames and commit them so the next person can see it without running it. Don't gate this on yourself; just do it.

The only hard rule: don't commit images > 5 MB (git history keeps every byte forever). The pre-commit hook (tools/check-images.sh) blocks oversized images; magick is installed, so downscale if needed: magick big.png -resize 50% -strip out.png (and -strip drops metadata, too). Pure scratch/throwaway frames still go in scratch/ (gitignored) — but anything worth showing belongs in the toy's examples/. (Rare override for an intentionally large asset: ALLOW_BIG_IMAGES=1.)

tools/install-hooks.sh
(Rare override for intentional lockfile surgery: ALLOW_MANUAL_DEPS=1 git commit.)

### House style (loose — it's a playground)
Always run Python via uv run, never bare python/python3. This is a hard convention — uv manages the interpreter and deps, so python3 on PATH is not to be relied on. For repo tooling that has no project deps, use uv run --no-project script.py. For workspace code, plain uv run resolves the env. (If you see a stray python3 anywhere, fix it.) Python: ruff for lint+format (ruff check, ruff format). Config in pyproject.toml. Line-length is not a build-breaker here. TS/JS: oxlint + prettier. Don't sweat it. Commit messages: short, dense, present-tense, lowercase is fine. Have fun with them.