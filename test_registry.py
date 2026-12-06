from src.data.registry import get_dataset


# Test valid dataset
dataset = get_dataset("wikiattack")

print("Dataset name:", dataset.name)

data = dataset.load()

print("\nShape:", data.shape)
print("\nColumns:", data.columns.tolist())


# Test invalid dataset
try:
    get_dataset("unknown")

except ValueError as error:
    print("\nError:", error)
