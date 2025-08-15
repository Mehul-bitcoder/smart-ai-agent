// TypeScript types for AI Response structures

export enum ResponseType {
  KNOWLEDGE_BLOG = "knowledge_blog",
  PRODUCT_SUGGESTION = "product_suggestion",
  CLARIFICATION = "clarification",
  GREETING = "greeting",
  HELP = "help",
  ERROR = "error",
  MIXED = "mixed",
}

export enum ContentType {
  TEXT = "text",
  TIPS = "tips",
  STEPS = "steps",
  PRODUCT_CARD = "product_card",
  IMAGE = "image",
  VIDEO = "video",
  INTERACTIVE = "interactive",
}

export interface KnowledgeTip {
  title: string;
  description: string;
  icon?: string;
  difficulty?: "beginner" | "intermediate" | "advanced";
  time_estimate?: string;
  materials?: string[];
}

export interface ProductSuggestion {
  product_id: string;
  name: string;
  description: string;
  price?: number;
  image_url?: string;
  why_relevant: string;
  category: string;
  rating?: number;
}

export interface ContentBlock {
  type: ContentType;
  title?: string;
  content: string | KnowledgeTip[] | ProductSuggestion[];
  metadata?: Record<string, any>;
}

export interface AIResponse {
  response_type: ResponseType;
  query: string;
  intent: string;
  confidence: number;

  // Main response content
  main_message: string;
  content_blocks: ContentBlock[];

  // Metadata for frontend rendering
  suggested_actions?: string[];
  follow_up_questions?: string[];

  // Performance metrics
  prompt_type_used: string;
  tokens_used: number;
  response_time: number;

  // Context for future interactions
  conversation_context?: Record<string, any>;
}

export interface FrontendResponseData {
  ui_template: string;
  response_data: AIResponse;
  rendering_hints: {
    show_knowledge_first: boolean;
    show_products: boolean;
    show_actions: boolean;
    show_follow_up: boolean;
  };
}

// Props for different template components
export interface KnowledgeBlogTemplateProps {
  query: string;
  mainMessage: string;
  tips: KnowledgeTip[];
  products?: ProductSuggestion[];
  suggestedActions?: string[];
  followUpQuestions?: string[];
  onActionClick?: (action: string) => void;
  onFollowUpClick?: (question: string) => void;
}

export interface ProductSuggestionTemplateProps {
  query: string;
  knowledgeContext: string;
  products: ProductSuggestion[];
  suggestedActions?: string[];
  followUpQuestions?: string[];
  onActionClick?: (action: string) => void;
  onFollowUpClick?: (question: string) => void;
}

export interface ClarificationTemplateProps {
  query: string;
  clarificationQuestion: string;
  suggestedActions?: string[];
  onActionClick?: (action: string) => void;
}

export interface GreetingTemplateProps {
  query: string;
  greetingMessage: string;
  suggestedActions?: string[];
  followUpQuestions?: string[];
  onActionClick?: (action: string) => void;
  onFollowUpClick?: (question: string) => void;
}
