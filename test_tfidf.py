
from src.features.tfidf import TfidfFeatureExtractor


texts = [
    "I love machine learning",
    "I love deep learning",
    "Machine learning is interesting",
    "Deep learning is powerful"
]


extractor = TfidfFeatureExtractor(
    ngram_range=(1, 2)
)

# Fit and transform
X = extractor.fit_transform(texts)

print("Matrix shape:", X.shape)

print("\nVocabulary size:")
print(extractor.get_vocabulary_size())

print("\nFeature names:")
print(extractor.get_feature_names())

print("\nTF-IDF matrix:")
print(X.toarray()) #type:ignore

print("\nMatrix type:")
print(type(X))

print("\nMatrix data type:")
print(X.dtype)#type:ignore

print("\nNumber of non-zero values:")
print(X.nnz)#type:ignore

print("\nMatrix density:")
density = X.nnz / (X.shape[0] * X.shape[1])#type:ignore
print(density)