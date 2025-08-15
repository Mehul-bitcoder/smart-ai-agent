# Debug Guide for Smart AI Agent

## 🚀 Quick Debug Commands

### 1. Check Debug Status

```bash
curl http://localhost:8000/debug/status
```

### 2. Toggle Debug Mode

```bash
# Enable verbose logging
curl http://localhost:8000/debug/toggle

# Check if enabled
curl http://localhost:8000/debug/status
```

### 3. Check Session State

```bash
curl http://localhost:8000/debug/session/default
```

## 🔍 Debug Modes

### Normal Mode (Default)

- Clean, concise logs
- Only essential information
- Fast performance

### Debug Mode

- Verbose logging with 🔍 prefix
- Full response data
- Detailed troubleshooting info
- Set via `DEBUG_MODE=true` in `.env` or toggle endpoint

## 📝 Log Levels

### Info Logs (Always visible)

```
[2025-08-15 16:33:26] Response summary: type=knowledge_blog, time=4.33s
[2025-08-15 16:33:26] ✅ Returning knowledge_blog
```

### Debug Logs (Only when DEBUG_MODE=true)

```
[2025-08-15 16:33:26] 🔍 DEBUG: Full response data
[2025-08-15 16:33:26] 🔍 DEBUG DATA: {'type': 'knowledge_blog', 'message': '...', ...}
```

## 🛠️ Troubleshooting Common Issues

### Frontend Rendering Issues

1. Check response type: `curl http://localhost:8000/debug/status`
2. Enable debug mode: `curl http://localhost:8000/debug/toggle`
3. Send a test message and check logs
4. Look for 🔍 DEBUG logs showing full response data

### Intent Classification Issues

1. Check intent analytics: `curl http://localhost:8000/analytics/intent-classification`
2. Look for intent classification logs in console
3. Verify rule-based classifier patterns

### Response Generation Issues

1. Check if LLM is responding
2. Verify retriever is finding documents
3. Look for knowledge_node logs

## 🔧 Environment Variables

```bash
# Enable debug mode permanently
DEBUG_MODE=true

# Other useful variables
OPENAI_API_KEY=your_key_here
LOG_LEVEL=DEBUG
```

## 📊 Monitoring Endpoints

- **Health Check**: `GET /health`
- **Debug Status**: `GET /debug/status`
- **Session Debug**: `GET /debug/session/{session_id}`
- **Intent Analytics**: `GET /analytics/intent-classification`

## 💡 Best Practices

1. **Use Normal Mode** for production
2. **Enable Debug Mode** only when troubleshooting
3. **Check logs** before asking for help
4. **Use debug endpoints** to isolate issues
5. **Monitor response times** in logs

## 🚨 Common Error Patterns

### "Objects are not valid as React child"

- Check if backend is sending complex objects where frontend expects strings
- Use debug mode to see full response structure
- Verify frontend component types match backend data

### "Unknown node" errors

- Check LangGraph agent configuration
- Verify all nodes are properly registered
- Look for routing issues in logs

### Intent classification failures

- Check rule-based classifier patterns
- Verify semantic analysis is working
- Look for confidence score issues
