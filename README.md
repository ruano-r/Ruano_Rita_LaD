This repository includes code used for the assignments and final squib of Language as Data.

In assignment 1 there are functions for data analysis.

In assignment 2 there are cuntions for comparing annotations and running Kappa values. There is also code for running and prompting qwen 0.6. 

In squib_mre_code there are a few annotated files, sinc they have a small amount of examples; a script for writting the LLM annotations of GPT to a TSV; and a script for separating relevant data from the rest, annotating it with gold labels, writing it to a file, and running some analysis on constituency tags done on those annotations.

Most of the code uses absolute paths for simplicicty, which can be altered when accessing the location of the ELAN annotation files. There are also relative paths that assume the file is being ran from within the folder of the document you are on.


