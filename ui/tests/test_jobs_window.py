"""What the service is processing (docs/design/d25-new-look.md, section 6)."""
from doc_explainer_ui.gui.widgets.common.rows import SHARE, TONE
from doc_explainer_ui.gui.windows.jobs_window import JobStatusWindow

JOBS = [{"job_id": "1", "filename": "old.pdf", "state": "failed", "progress": 0.12, "created_at": "2026-12-01", "error": {"message": "Page 4 has no text.", "code": "x"}},
        {"job_id": "2", "filename": "new.pdf", "state": "running", "progress": 0.46, "created_at": "2026-12-02", "stage": "Finding concepts"},
        {"job_id": "3", "filename": "done.pdf", "state": "succeeded", "progress": 0.9, "created_at": "2026-11-30"}]


def test_each_job_shows_its_state_its_progress_and_what_it_does(qapp):
    w = JobStatusWindow()
    w.set_jobs(JOBS)
    assert [[w.table.item(r, c).text() for c in range(4)] for r in range(3)] == [
        ["new.pdf", "Processing", "46%", "Finding concepts"], ["old.pdf", "Failed", "12%", "Page 4 has no text."], ["done.pdf", "Done", "100%", ""]]
    assert [w.table.item(r, 1).data(TONE) for r in range(3)] == ["good", "warn", ""] and w.table.item(0, 2).data(SHARE) == 0.46
    assert w.status.text().startswith("1 active, 3 in all")


def test_what_can_be_done_with_the_selected_job(qapp):
    w, paused = JobStatusWindow(), []
    w.pause_requested.connect(paused.append)
    assert not w.pause_button.isEnabled() and w.bar.name.text() == ""
    w.set_jobs(JOBS)
    assert w.bar.name.text() == "new.pdf" and not w.resume_button.isEnabled()
    w.pause_button.click()
    assert paused == ["2"]
    w.table.selectRow(1)
    assert w.bar.name.text() == "old.pdf" and not w.pause_button.isEnabled() and not w.cancel_button.isEnabled()


def test_the_details_are_there_when_they_are_asked_for_and_stay_while_it_refreshes(qapp):
    w = JobStatusWindow()
    w.set_jobs(JOBS)
    w.table.selectRow(1)
    assert w.details.isHidden()
    w.details_button.click()
    w.set_jobs(JOBS)
    assert not w.details.isHidden() and "Page 4 has no text." in w.details.toPlainText()
