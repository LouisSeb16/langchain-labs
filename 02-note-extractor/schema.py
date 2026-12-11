from pydantic import BaseModel, Field


class ActionItem(BaseModel):
    task: str = Field(description="What needs to be done")
    owner: str | None = Field(
        default=None, description="Who is responsible, only if the note says so"
    )
    due: str | None = Field(
        default=None, description="Deadline as written in the note, only if mentioned"
    )


class MeetingNote(BaseModel):
    title: str = Field(description="A short title for the meeting")
    summary: str = Field(description="A one or two sentence summary")
    decisions: list[str] = Field(description="Decisions that were actually made")
    open_questions: list[str] = Field(
        description="Ideas or questions that were raised but not decided"
    )
    action_items: list[ActionItem] = Field(description="Tasks that need doing")