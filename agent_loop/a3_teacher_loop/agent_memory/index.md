# Agent Memory Index

WP6 host memory layout for the manager/teacher split defined by documents 21, 22, 27, and 27.1.

- `shared/`: common task/interface/rule material and host-generated teacher-safe node status.
- `manager/`: manager-only loop, budget, intervention, and node decision experience.
- `teacher/`: teacher-only visual diagnosis and restricted-operation experience.
- `proposals/teacher/`: append-only teacher candidates. Manager reads only host-authorized proposal files.
- `proposals/manager/`: optional manager candidates before promotion.
- `proposals/shared/`: shared candidates before controlled promotion.
- `retired/`: superseded versions retained for traceability.
- Historical `runs/agent_loop/sol_memory/` remains read-only and is not copied or rewritten by this store.

Every promoted or generated record must carry source and version date. Runtime updates create new versioned files and never overwrite prior memory.
