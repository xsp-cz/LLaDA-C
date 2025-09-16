This is a simple but more efficient implementation of classifier guidance on DLLMs, especially LLaDA-8B.
For more details, one may check our [paper](https://cloud.tsinghua.edu.cn/f/9cff4c2d603c40e4a316/).

**Environment:** The same as LLaDA

**Setup:** Clone the directory of LLaDA repository and move these files to the root directory of the repo.

**`preprocess_amazon.py`**  
  Script to preprocess Amazon Polarity dataset (or other dataset if you want) for classifier training.  
  We clip long comments and pad short comments with `[MASK]` so that all data has equal length of 256 tokens.  
  We also randomly mask some tokens to align with the original training method.

**`train_classifier.py`**  
  Script used to train the classifier on Amazon Polarity dataset for sentiment classification task.

**`classifier_guided_generate.py`**  
  Script modified from the original `generate.py` file in LLaDA that incorporates classifier guidance.

**`finetune_llada.py`**
  Script of SFT for LLaDA on a single GPU.

**`finetune_llada_multi.py`**
  Script of SFT for LLaDA on multiple GPUs.

**`finetune_mdm.py`**
  Script of SFT for MDM on a single GPU.