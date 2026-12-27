"""Fetch every public issue, with comments, and split it into chunks."""
import json
import re
import urllib.request

from .settings import need

QUERY = """
query($owner:String!,$name:String!,$after:String){
  repository(owner:$owner,name:$name){
    issues(first:25,after:$after,orderBy:{field:CREATED_AT,direction:ASC}){
      pageInfo{hasNextPage endCursor}
      nodes{number title body state url createdAt author{__typename}
        comments(first:100){totalCount nodes{body author{__typename}}}}}}}
"""


def is_bot(node):
    return (node.get("author") or {}).get("__typename") == "Bot"


def to_issue(node):
    comments = node["comments"]
    return {
        "number": node["number"], "title": node["title"], "body": node["body"] or "",
        "state": node["state"], "url": node["url"], "created_at": node["createdAt"],
        "comments": [c["body"] for c in comments["nodes"] if not is_bot(c)],
        "comments_cut": max(0, comments["totalCount"] - len(comments["nodes"])),
    }


def fetch(slug):
    owner, name = slug.split("/")
    after, issues = None, []
    while True:
        request = urllib.request.Request(
            "https://api.github.com/graphql",
            data=json.dumps({"query": QUERY, "variables": {"owner": owner, "name": name, "after": after}}).encode(),
            headers={"Authorization": f"Bearer {need('GITHUB_TOKEN')}", "User-Agent": "ragpoc"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        if data.get("errors"):
            raise SystemExit(f"GitHub returned an error: {data['errors']}")
        page = data["data"]["repository"]["issues"]
        issues += [to_issue(n) for n in page["nodes"] if not is_bot(n)]
        print(f"  {len(issues)} issues", flush=True)
        if not page["pageInfo"]["hasNextPage"]:
            return issues
        after = page["pageInfo"]["endCursor"]


def chunk(issues, words=220, overlap=40):
    """Word windows. Every chunk repeats the issue number and title."""
    chunks = []
    for issue in issues:
        tokens = "\n\n".join([issue["body"], *issue["comments"]]).split()
        start = 0
        while True:
            text = " ".join(tokens[start:start + words])
            chunks.append({"issue": issue["number"], "text": f"Issue #{issue['number']}: {issue['title']}\n{text}"})
            if start + words >= len(tokens):
                break
            start += words - overlap
    return chunks


def references(issue, known):
    """Issue numbers a person linked from this issue."""
    text = "\n".join([issue["body"], *issue["comments"]])
    found = {int(n) for n in re.findall(r"(?<![\w/])#(\d+)\b", text)}
    found |= {int(n) for n in re.findall(r"/issues/(\d+)\b", text)}
    return sorted((found & known) - {issue["number"]})
