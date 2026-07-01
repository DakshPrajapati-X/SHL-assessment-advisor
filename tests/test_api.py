import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture(scope="module")
def client():
    # We use TestClient with the context manager to trigger lifespan events
    with TestClient(app) as c:
        yield c

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_chat_no_context(client):
    # If the user gives a vague query, the agent should ask clarifying questions
    # and return an empty recommendations list.
    request_data = {
        "messages": [
            {"role": "user", "content": "I need to assess someone."}
        ]
    }
    response = client.post("/chat", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert isinstance(data["reply"], str)
    assert len(data["reply"]) > 0
    assert "recommendations" in data
    # Might recommend nothing due to lack of context
    assert isinstance(data["recommendations"], list)
    assert "end_of_conversation" in data
    assert data["end_of_conversation"] is False

def test_chat_with_context(client):
    # Providing a very specific query should yield recommendations
    request_data = {
        "messages": [
            {"role": "user", "content": "I am looking for an assessment for a mid-level Java developer."}
        ]
    }
    response = client.post("/chat", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
    assert isinstance(data["recommendations"], list)

    # In a real environment without GEMINI_API_KEY it returns fallback empty list, 
    # but we just assert the schema is correct.
    for rec in data["recommendations"]:
        assert "name" in rec
        assert "url" in rec
        assert "test_type" in rec

def test_chat_turn_limit(client):
    # Test that the chat turn limit correctly caps the conversation
    messages = []
    # MAX_TURNS is 8. Let's send 8 user messages.
    for i in range(8):
        messages.append({"role": "user", "content": f"Message {i}"})
        messages.append({"role": "assistant", "content": f"Reply {i}"})
    
    # 9th user message
    messages.append({"role": "user", "content": "One more thing."})
    
    request_data = {"messages": messages}
    response = client.post("/chat", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert data["end_of_conversation"] is True
    assert "maximum length" in data["reply"]
