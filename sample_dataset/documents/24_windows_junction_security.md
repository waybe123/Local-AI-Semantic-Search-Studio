# Protecting Directory Walkers Against Symlink Loops

Before descending into subdirectories, the file discovery walker checks POSIX symlinks and Windows FILE_ATTRIBUTE_REPARSE_POINT flags. Skipping junctions prevents infinite traversal cycles and unauthorized directory escapes.
