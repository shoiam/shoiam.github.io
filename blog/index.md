---
title: Blog
---

# Blog

{% assign posts = site.pages | sort: "date" | reverse %}
{% for post in posts %}{% if post.dir == "/blog/" and post.name != "index.md" %}
- [{{ post.title }}]({{ post.url }}){% if post.date %} ({{ post.date | date: "%Y-%m-%d" }}){% endif %}
{%- endif %}{% endfor %}
