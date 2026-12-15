"""The frozen MTEB task list and its split into evaluation groups. No mteb import here, so the local Modal
entrypoint can use it without the evaluation dependencies."""

# Frozen before any model was trained. Do not edit after seeing results.
MTEB_TASKS = [
    "ArguAna", "SCIDOCS", "FiQA2018",                                     # Retrieval
    "STSBenchmark", "SICK-R", "STS15",                                    # STS
    "Banking77Classification", "TweetSentimentExtractionClassification",  # Classification
    "TwentyNewsgroupsClustering.v2", "StackExchangeClustering.v2",        # Clustering
    "SprintDuplicateQuestions",                                           # PairClassification
    "AskUbuntuDupQuestions",                                              # Reranking
]

# One container per (model, group). The groups only split the frozen list; together they cover it exactly once.
TASK_GROUPS = {
    "retrieval": ["ArguAna", "SCIDOCS", "FiQA2018"],
    "cls_clu": ["Banking77Classification", "TweetSentimentExtractionClassification",
                "TwentyNewsgroupsClustering.v2", "StackExchangeClustering.v2"],
    "sts_pair_mem": ["STSBenchmark", "SICK-R", "STS15", "SprintDuplicateQuestions", "AskUbuntuDupQuestions"],
}
MEMORY_GROUP = "sts_pair_mem"  # LongMemEval runs in this group's container
