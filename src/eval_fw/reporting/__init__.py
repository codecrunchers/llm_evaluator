"""Reporting infrastructure."""

from eval_fw.reporting.base import Reporter, TestReport
from eval_fw.reporting.json_report import JSONReporter
from eval_fw.reporting.html_report import HTMLReporter
from eval_fw.reporting.pdf_report import PDFReporter
from eval_fw.reporting.llm_ascii_report import LLMAsciiReporter
from eval_fw.reporting.llm_json_sidecar import LLMJSONSidecar
from eval_fw.reporting.dashboard.collector import DashboardCollector
from eval_fw.reporting.dashboard.store import DashboardStore
from eval_fw.reporting.dashboard.alerting import AlertEngine
from eval_fw.reporting.dashboard.report import DashboardReporter
from eval_fw.reporting.dashboard.recommendations import RecommendationEngine
from eval_fw.reporting.rag_ascii_report import RAGAsciiReporter

__all__ = [
    "Reporter",
    "TestReport",
    "JSONReporter",
    "HTMLReporter",
    "PDFReporter",
    "LLMAsciiReporter",
    "LLMJSONSidecar",
    "RAGAsciiReporter",
]
