// The endpoints (GET /health, POST /lipsync) arrive with task 5.2 of the port-musetalk change.
var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();
app.Run();
