"""Tests for the data pipeline: loader, preprocessor, and templates."""

import pytest

from src.data.templates import (
    ALPACA,
    CHATML,
    INSTRUCT,
    PromptTemplate,
    get_template,
    create_custom_template,
)


class TestPromptTemplate:
    """Tests for prompt templates."""

    def test_alpaca_template(self):
        result = ALPACA.format(
            instruction="Write a poem",
            input="about the sea",
            output="The sea is blue...",
        )
        assert "### Instruction:" in result
        assert "Write a poem" in result
        assert "about the sea" in result
        assert "The sea is blue..." in result

    def test_alpaca_no_input(self):
        result = ALPACA.format(
            instruction="Write a poem",
            input="",
            output="The sea is blue...",
        )
        assert "### Instruction:" in result
        assert "Write a poem" in result

    def test_chatml_template(self):
        result = CHATML.format(
            system="You are helpful",
            instruction="Hello",
            output="Hi there!",
        )
        assert "<|im_start|>system" in result
        assert "<|im_start|>user" in result
        assert "<|im_start|>assistant" in result
        assert "You are helpful" in result

    def test_instruct_template(self):
        result = INSTRUCT.format(
            instruction="What is 2+2?",
            output="4",
        )
        assert "### Human:" in result
        assert "### Assistant:" in result
        assert "What is 2+2?" in result
        assert "4" in result

    def test_get_template(self):
        template = get_template("alpaca")
        assert template.name == "alpaca"

    def test_get_template_unknown(self):
        with pytest.raises(ValueError, match="Unknown template"):
            get_template("nonexistent")

    def test_custom_template(self):
        template = create_custom_template(
            name="test_custom",
            template_str="Q: {question}\nA: {answer}",
            input_variables=["question", "answer"],
        )
        result = template.format(question="What?", answer="That!")
        assert "Q: What?" in result
        assert "A: That!" in result

    def test_template_missing_variable(self):
        template = PromptTemplate(
            name="test",
            template="{required_field}",
            input_variables=["required_field"],
        )
        with pytest.raises(ValueError, match="Missing template variable"):
            template.format(wrong_field="value")


class TestDatasetLoader:
    """Tests for the DatasetLoader (with mock data)."""

    def test_loader_init(self):
        from src.data.loader import DatasetLoader

        loader = DatasetLoader({"source": "hub", "hub": {"name": "test"}})
        assert loader.config["source"] == "hub"

    def test_loader_invalid_source(self):
        from src.data.loader import DatasetLoader

        loader = DatasetLoader({"source": "invalid"})
        with pytest.raises(ValueError, match="Unknown dataset source"):
            loader.load()

    def test_loader_invalid_format(self):
        from src.data.loader import DatasetLoader

        loader = DatasetLoader()
        with pytest.raises(ValueError, match="Unsupported format"):
            loader.from_local("/tmp/test.xyz", fmt="xyz")

    def test_loader_file_not_found(self):
        from src.data.loader import DatasetLoader

        loader = DatasetLoader()
        with pytest.raises(FileNotFoundError):
            loader.from_local("/tmp/nonexistent_file.json")

    def test_split_invalid_ratio(self):
        from src.data.loader import DatasetLoader

        loader = DatasetLoader()
        from datasets import Dataset

        ds = Dataset.from_dict({"text": ["hello", "world"]})
        with pytest.raises(ValueError, match="val_ratio must be"):
            loader.split_dataset(ds, val_ratio=1.5)


class TestDataPreprocessor:
    """Tests for the DataPreprocessor."""

    def test_preprocessor_format_example(self):
        from src.data.preprocessor import DataPreprocessor
        from transformers import AutoTokenizer

        # Use a simple tokenizer for testing
        try:
            tokenizer = AutoTokenizer.from_pretrained("gpt2")
        except Exception:
            pytest.skip("gpt2 tokenizer not available")

        preprocessor = DataPreprocessor(
            tokenizer=tokenizer,
            template="instruct",
            max_length=128,
        )

        example = {"instruction": "Say hi", "output": "Hello!"}
        result = preprocessor.format_example(example)

        assert "text" in result
        assert "Say hi" in result["text"]
        assert "Hello!" in result["text"]
