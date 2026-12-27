"""Manual, offline-only VisA rebuild, avoiding duplication of active indexing."""
if __name__=="__main__":
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    from a_check_gpu import experiment
    from a_results import latest,file,status
    from local_annotations import inputs

    project = Path(__file__).resolve().parent
    if sys.platform!="linux" or Path(sys.prefix).name not in {"qwen38-gpu","triad"} or project.parent.name!="code":
        raise RuntimeError("Use the project's Linux Conda environment")
    owner = project.parent.parent
    previous = latest(owner,"rebuild")
    if previous is not None:
        status(previous)
        journal = file(previous,"commands.log")
        failed = journal.is_file() and "Stage failed " in journal.read_text(encoding="utf8")
        populated = file(previous,"dataset/rgb").is_dir()
        if file(previous,"dataset/checks.json").exists() or (populated and not failed):
            raise SystemExit("An existing rebuild has started copying photos or already finished. No duplicate run.")
    inputs(owner)
    experiment("rebuild_local",3)
