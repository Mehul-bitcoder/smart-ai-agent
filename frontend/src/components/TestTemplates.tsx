import React from "react";
import { AIResponse, ResponseType, ContentType } from "../types/ai-response";
import AIResponseRenderer from "./AIResponseRenderer";

const TestTemplates: React.FC = () => {
  // Test data for different response types
  const testResponses: AIResponse[] = [
    {
      response_type: ResponseType.GREETING,
      query: "Hello!",
      intent: "GREETING",
      confidence: 0.95,
      main_message:
        "Welcome to Beautiful Homes! I'm your AI home decor assistant. I can help you with design tips, product recommendations, and expert advice to create the perfect space.",
      content_blocks: [
        {
          type: ContentType.TEXT,
          title: "Welcome",
          content:
            "Welcome to Beautiful Homes! I'm your AI home decor assistant.",
        },
      ],
      prompt_type_used: "standard_optimized",
      tokens_used: 120,
      response_time: 2.1,
    },
    {
      response_type: ResponseType.KNOWLEDGE_BLOG,
      query: "How do I create a cozy bedroom atmosphere?",
      intent: "BLOG_QUERY",
      confidence: 0.88,
      main_message:
        "Creating a cozy bedroom atmosphere involves thoughtful lighting, color selection, and texture layering. Start with warm, soft lighting and build from there.",
      content_blocks: [
        {
          type: ContentType.TEXT,
          title: "Knowledge & Guidance",
          content:
            "Creating a cozy bedroom atmosphere involves thoughtful lighting, color selection, and texture layering.",
        },
        {
          type: ContentType.TIPS,
          title: "Practical Tips & Advice",
          content: [
            {
              title: "Layer Your Lighting",
              description: "Use ambient, task, and accent lighting for depth",
              difficulty: "beginner",
              time_estimate: "30 minutes",
              materials: ["table lamps", "floor lamps", "string lights"],
            },
            {
              title: "Choose Warm Colors",
              description:
                "Opt for warm tones like cream, beige, and soft grays",
              difficulty: "beginner",
              time_estimate: "15 minutes",
              materials: ["paint samples", "color swatches"],
            },
          ],
        },
      ],
      prompt_type_used: "standard_optimized",
      tokens_used: 180,
      response_time: 3.2,
    },
    {
      response_type: ResponseType.CLARIFICATION,
      query: "I need furniture",
      intent: "CLARIFY",
      confidence: 0.65,
      main_message:
        "I'd love to help you find the perfect furniture! To give you the best recommendations, could you tell me which room you're furnishing and what style you prefer?",
      content_blocks: [
        {
          type: ContentType.TEXT,
          title: "Need More Information",
          content:
            "I'd love to help you find the perfect furniture! To give you the best recommendations, could you tell me which room you're furnishing and what style you prefer?",
        },
      ],
      prompt_type_used: "standard_optimized",
      tokens_used: 95,
      response_time: 2.8,
    },
  ];

  const handleActionClick = (action: string) => {
    console.log("Action clicked:", action);
  };

  const handleFollowUpClick = (question: string) => {
    console.log("Follow-up clicked:", question);
  };

  return (
    <div className="test-templates p-6 bg-gray-50 min-h-screen">
      <div className="max-w-6xl mx-auto">
        <h1 className="text-3xl font-bold text-gray-800 mb-8 text-center">
          🧪 Template Testing Dashboard
        </h1>

        <div className="mb-8 p-4 bg-blue-50 border border-blue-200 rounded-lg">
          <h2 className="text-xl font-semibold text-blue-800 mb-2">
            Test Instructions
          </h2>
          <p className="text-blue-700">
            This page tests all the different AI response templates. Each
            section below shows how a different response type would be rendered.
            Check the browser console for action and follow-up click events.
          </p>
        </div>

        {testResponses.map((response, index) => (
          <div key={index} className="mb-8">
            <div className="mb-4 p-3 bg-gray-100 rounded-lg">
              <h3 className="text-lg font-semibold text-gray-800">
                Test {index + 1}:{" "}
                {response.response_type.replace("_", " ").toUpperCase()}
              </h3>
              <p className="text-sm text-gray-600">
                Query: "{response.query}" | Intent: {response.intent} |
                Confidence: {(response.confidence * 100).toFixed(1)}%
              </p>
            </div>

            <AIResponseRenderer
              response={response}
              onActionClick={handleActionClick}
              onFollowUpClick={handleFollowUpClick}
            />
          </div>
        ))}

        <div className="mt-12 p-6 bg-green-50 border border-green-200 rounded-lg text-center">
          <h2 className="text-xl font-semibold text-green-800 mb-2">
            ✅ All Templates Working!
          </h2>
          <p className="text-green-700">
            If you can see all the templates above with proper styling and
            functionality, the frontend UI template system is working correctly.
          </p>
        </div>
      </div>
    </div>
  );
};

export default TestTemplates;
