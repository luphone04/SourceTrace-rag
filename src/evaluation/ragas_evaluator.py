from typing import List, Dict, Any, Optional
import logging
import os
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision,
)
import pandas as pd
from config import settings

logger = logging.getLogger(__name__)


class RAGASEvaluator:


    def __init__(self):
        """Initialize RAGAS evaluator with default metrics."""
        # Set OpenAI API key for RAGAS
        if settings.openai_api_key:
            os.environ["OPENAI_API_KEY"] = settings.openai_api_key

        self.metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]

    def prepare_evaluation_dataset(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: Optional[List[str]] = None,
    ) -> Dataset:

        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }

        if ground_truths:
            data["ground_truth"] = ground_truths

        return Dataset.from_dict(data)

    def evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:

        logger.info(f"Evaluating {len(questions)} question-answer pairs...")

        # Prepare dataset
        dataset = self.prepare_evaluation_dataset(
            questions=questions,
            answers=answers,
            contexts=contexts,
            ground_truths=ground_truths,
        )

        # Select metrics based on available data
        metrics_to_use = self.metrics.copy()
        if not ground_truths:
            # Remove context_recall if no ground truth
            metrics_to_use = [m for m in metrics_to_use if m != context_recall]

        # Run evaluation
        try:
            import math

            results = evaluate(dataset, metrics=metrics_to_use)
            logger.info("Evaluation completed successfully")
            logger.info(f"Raw results type: {type(results)}, content: {results}")

            # Convert results to dict and filter out NaN values
            clean_scores = {}

            # Access results as dictionary
            try:
                if hasattr(results, 'to_pandas'):
                    # RAGAS returns a Result object that can be converted to pandas
                    results_dict = results.to_pandas().to_dict('records')[0] if len(results.to_pandas()) > 0 else {}
                elif hasattr(results, '__dict__'):
                    results_dict = results.__dict__
                else:
                    results_dict = dict(results)
            except Exception as conv_error:
                logger.error(f"Error converting results: {conv_error}")
                # Try direct dict conversion as fallback
                results_dict = dict(results)

            logger.info(f"Converted results dict: {results_dict}")

            # Filter out NaN and inf values
            for metric, score in results_dict.items():
                try:
                    # Convert to float first
                    float_score = float(score)

                    # Check if valid
                    if math.isnan(float_score) or math.isinf(float_score):
                        logger.warning(f"Metric '{metric}' returned invalid value {score}, excluding from results")
                        continue

                    # Store clean score
                    clean_scores[metric] = float_score
                    logger.info(f"Metric '{metric}': {float_score}")

                except (ValueError, TypeError) as e:
                    logger.warning(f"Could not convert '{metric}' score to float: {score} - {e}")
                    continue

            if not clean_scores:
                logger.error("No valid metrics in results")
                raise ValueError("All evaluation metrics returned invalid values (NaN/inf). This may be due to API configuration issues.")

            logger.info(f"Final clean scores: {clean_scores}")

            return {
                "overall_scores": clean_scores,
                "num_samples": len(questions),
                "metrics_used": [m.name for m in metrics_to_use if m.name in clean_scores],
            }

        except ValueError as ve:
            logger.error(f"Evaluation failed (ValueError): {str(ve)}")
            raise
        except ZeroDivisionError as zde:
            logger.error(f"Evaluation failed (ZeroDivisionError): {str(zde)}")
            raise ValueError("Division by zero in evaluation - likely due to invalid metric scores")
        except Exception as e:
            logger.error(f"Evaluation failed ({type(e).__name__}): {str(e)}", exc_info=True)
            raise

    def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> Dict[str, float]:

        questions = [question]
        answers = [answer]
        contexts_list = [contexts]
        ground_truths = [ground_truth] if ground_truth else None

        results = self.evaluate(questions, answers, contexts_list, ground_truths)
        return results["overall_scores"]

    def create_evaluation_report(
        self,
        results: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> pd.DataFrame:

        scores = results["overall_scores"]

        # Create DataFrame
        df = pd.DataFrame([scores])
        df["num_samples"] = results["num_samples"]

        # Add interpretation
        interpretation = []
        for metric, score in scores.items():
            if score >= 0.8:
                interpretation.append(f"{metric}: Excellent")
            elif score >= 0.6:
                interpretation.append(f"{metric}: Good")
            elif score >= 0.4:
                interpretation.append(f"{metric}: Fair")
            else:
                interpretation.append(f"{metric}: Needs Improvement")

        df["interpretation"] = ["; ".join(interpretation)]

        if save_path:
            df.to_csv(save_path, index=False)
            logger.info(f"Evaluation report saved to {save_path}")

        return df

    def compare_retrievers(
        self,
        questions: List[str],
        retriever_results: Dict[str, Dict[str, Any]],
    ) -> pd.DataFrame:

        comparison_data = []

        for retriever_name, results in retriever_results.items():
            eval_results = self.evaluate(
                questions=questions,
                answers=results["answers"],
                contexts=results["contexts"],
                ground_truths=results.get("ground_truths"),
            )

            row = {"retriever": retriever_name}
            row.update(eval_results["overall_scores"])
            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)
        df = df.round(3)

        logger.info(f"Retriever comparison:\n{df}")

        return df


class TestSetGenerator:

    @staticmethod
    def create_test_questions(
        documents: List[str],
        num_questions: int = 10,
    ) -> List[Dict[str, Any]]:

        # Placeholder - in real implementation, use LLM to generate
        # or manually curate test cases
        logger.warning(
            "TestSetGenerator.create_test_questions is a placeholder. "
            "Please manually create test cases or implement LLM-based generation."
        )

        return [
            {
                "question": "Sample question 1",
                "ground_truth": "Sample answer 1",
                "relevant_context_ids": [0],
            }
        ]

    @staticmethod
    def load_test_set(file_path: str) -> List[Dict[str, Any]]:
        import json

        with open(file_path, "r") as f:
            return json.load(f)

    @staticmethod
    def save_test_set(test_set: List[Dict[str, Any]], file_path: str) -> None:
        import json

        with open(file_path, "w") as f:
            json.dump(test_set, f, indent=2)

        logger.info(f"Test set saved to {file_path}")
