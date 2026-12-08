from fastapi.testclient import TestClient

from gif_search.api import create_app


def test_health(engine):
    client = TestClient(create_app(engine))
    assert client.get("/health").json() == {"status": "ok", "indexed": 8}


def test_search_endpoint(engine):
    client = TestClient(create_app(engine))
    body = client.get("/search", params={"q": "dog frisbee", "k": 2}).json()
    assert body["query"] == "dog frisbee"
    assert len(body["results"]) == 2
    assert body["results"][0]["description"] == "a dog catches a frisbee"


def test_search_validates_parameters(engine):
    client = TestClient(create_app(engine))
    assert client.get("/search", params={"q": ""}).status_code == 422
    assert client.get("/search", params={"q": "cat", "k": 500}).status_code == 422


def test_html_page_escapes_query(engine):
    client = TestClient(create_app(engine))
    html = client.get("/", params={"q": "<script>cat</script>"}).text
    assert "<script>cat" not in html
    assert "&lt;script&gt;" in html
