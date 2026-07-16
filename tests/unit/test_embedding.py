from retrieval.embeddings import embeddings


def test_embedding():

    vector = embeddings.embed_query("Azure AI Foundry embedding test")

    assert vector

    print("Embedding dimension:", len(vector))


if __name__ == "__main__":
    test_embedding()
