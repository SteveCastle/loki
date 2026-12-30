# Similarity and embedding review

## What a result should mean

1. A single indexed image queried against its own embedding space has cosine similarity 1 to itself. Identical vectors tie. The reference wins ties when eligible, even when the result limit is one. Filters can exclude it. A perfect vector match alone cannot prove file identity.
2. A cosine score depends on the encoder, preprocessing, normalization and centering. The [Faiss metric guide](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances) explains why a dot product on unit vectors computes cosine similarity. Subtracting a library mean changes that space.
3. A learned classifier applies its own weights and intercept. Its bounded score indicates strength relative to the learned boundary. Estimating probability requires [calibration on independent examples](https://scikit-learn.org/stable/modules/calibration.html).
4. A result from multiple indexes needs an ordering key. [Reciprocal rank fusion](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) combines lists with different score distributions. A first-place rank says nothing about absolute similarity. In mixed searches a stronger displayed similarity can appear below a result supported by multiple indexes.

## Corrected in this change

- **Single-image lookup.** The previous Everything merge alternated video and photo results starting with video, then replaced scores with 61 / (61 + position). First place always displayed 100%. The frame lookup also decoded a still image again instead of reusing its indexed vector. The reference and duplicates could lose both rank and score.
- **Compatible comparisons.** Everything now uses the stored still embedding for the matching frame model. It compares photos and compatible frames with plain cosine, including with a warmed, mean-centered photo index. Photo-only search keeps its existing centered ranking. Both respect filters, with the source first among exact ties. A single trained Photo classifier can also rank frames and photos directly on its own score.
- **Independent rankings.** A single still query uses one appearance ranking. Other multi-index queries can still use rank fusion. A failed optional motion encoding cannot block still-image lookup in Everything. The API preserves the underlying measurement in `similarityScore` when fusion replaces `score`. Concept badges use `momentConceptScore`. Ordinary percentages reserve 100% for similarity within 0.000001 of one.

See [frame search](../media-server/tasks/moment_search.go), [photo merge](../media-server/tasks/moment_photo.go), [result expansion](../media-server/moments_api.go), and [badge formatting](../src/renderer/query/moments.ts).

## Implemented safeguards

| Area | Behavior | Verification |
| --- | --- | --- |
| Still-image ranking | Motion and alternate frame tracks can nominate windows. The [photo merge](../media-server/tasks/moment_photo.go) chooses the strongest compatible indexed frame inside each half-open window. Unscored windows follow all comparable results. | [Mixed models, stale frames, filters and exact ties](../media-server/tasks/moment_similarity_test.go) |
| Freshness | New photo vectors carry source size, nanosecond mtime and a profile derived from the image model checksum, preprocessing and pooling. The worker rechecks before publication. S3 uses the library’s last observed metadata. | [Changed source, stale writer and profile changes](../media-server/tasks/embedding_revision_test.go) |
| Merges | [Server](../media-server/media/embedding_merge.go) and [desktop](../src/main/merge-embeddings.ts) compare full file digests and recheck file metadata before copying a compatible vector. For known models the server can process a saved repair request after an offline merge. | [Desktop merge tests](../src/__tests__/merge-item-metadata.test.ts) and [server tests](../media-server/media_merge_api_test.go) |
| Invalid vectors | Check byte length, dimension, finite components and nonzero norm. Keep rejected rows available for inspection. A single invalid sample no longer breaks an otherwise valid video scan. | [Vector validation](../media-server/embedindex/validation_test.go) and [stream tests](../media-server/media/embedding_stream_test.go) |
| Index startup | [Stream](../media-server/media/embedding_stream.go) in pages of 512 and replay committed changes before publishing the private index. A library switch cancels publication for the previous database. | [Insert, update, delete and switch during rebuild](../media-server/tasks/vector_rebuild_test.go) |
| Preprocessing | Select the first real video stream and prefer its duration, then fall back to the container. Apply JPEG EXIF orientation before resizing, with transparency composited over white. | [Attached cover and longer audio](../media-server/tasks/embedding_poster_test.go) and [EXIF tests](../media-server/onnxtag/orientation_test.go) |
| Temporal decisions | For refined single-concept searches use the training feature extractor and learned bias on up to eight leaders and four near misses. Preserve the linear result on decode failure. Keep the original sample and playback timestamp separately for feedback. | [Temporal tests](../media-server/tasks/moment_concept_temporal_test.go) and [feedback tests](../media-server/tasks/tag_concept_match_test.go) |
| Signed terms | Negative weights steer ranking away from the concept. Only accepted positive classifiers supply badges. | [Signed and overlapping phrases](../media-server/tasks/moment_concept_test.go) |

## Upgrading a library

Existing vectors with a blank profile remain readable. Older Photo classifiers keyed by model ID still load. To apply the new JPEG or poster handling to an old embedding, select the files and re-embed with overwrite enabled. If old metadata is missing, the server cannot reconstruct the original file revision. A direct reference lookup can check the current local file. Library-wide searches rely on observed source updates, avoiding a filesystem scan per query.

After index startup, inspect `GET /api/index/status` and `GET /api/index/missing?invalid=true` for rejected photo rows. Re-embed those paths with overwrite enabled. An ordinary Photo image search can still change order after startup when the library mean becomes available. Single-image Everything queries use plain cosine in both paths.

## How to evaluate later

Keep the exact vector scan as a correctness reference. Pin a small set of reviewed queries for exact copies, near duplicates, different scenes sharing a subject, short motions, mixed descriptions and hard negatives. Keep all clips and duplicate copies from one source in the same evaluation partition. Track reference rank, duplicate recall at K, precision at K, and whether a returned timestamp falls inside a reviewed interval. Compare cold SQLite results with warmed memory results. Examine classifier reliability on held-out sources before changing cutoffs. No benchmark run is required to verify the deterministic regression tests.
