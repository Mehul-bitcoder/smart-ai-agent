import React, { useState, useRef, useEffect, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Send, Bot } from "lucide-react";
import { v4 as uuidv4 } from "uuid";
import ChatMessage from "./components/ChatMessage";
import AnimatedTextarea from "./components/AnimatedTextarea";
import TypingIndicator from "./components/TypingIndicator";
import DarkModeToggle from "./components/DarkModeToggle";
import { useDarkMode } from "./hooks/useDarkMode";
import logoImage from "./assets/images/logos/BH-AP-logo.png";
import logoImageMain from "./assets/images/logos/bh-logo-main.png";
import logoImageAP from "./assets/images/logos/asian-paint-ap-logo.png";

interface Product {
  name: string;
  price: string;
  url: string;
  featuredImg?: string;
  discounted_price?: string;
  discount_percentage?: string;
  // Add metadata field for backend data
  metadata?: {
    product_image?: string;
    [key: string]: any;
  };
}

interface ProductResponseData {
  type: string;
  summary: string;
  products: Product[];
}

interface CategoryNotFoundData {
  type: string;
  requested_category: string;
  available_categories: string[];
  message: string;
}

interface BudgetConstraintData {
  type: string;
  category: string;
  requested_budget: string;
  message: string;
}

interface CategoryListData {
  type: string;
  categories: string[];
  message: string;
}

interface ProductDetailData {
  type: string;
  product_name: string;
  details: Record<string, string>;
  message: string;
}

interface TextResponseData {
  type: string;
  message: string;
}

interface Message {
  id: string;
  content:
    | string
    | ProductResponseData
    | ProductDetailData
    | CategoryNotFoundData
    | BudgetConstraintData
    | CategoryListData
    | TextResponseData
    | string[];
  sender: "user" | "ai";
  timestamp: Date;
  userQuery?: string;
}

function App() {
  const { isDark, toggleTheme, mounted } = useDarkMode();

  // Generate a unique session ID for this conversation
  const [sessionId] = useState(() => {
    // Check if we have a stored session ID
    const stored = localStorage.getItem("chat_session_id");
    if (stored) return stored;

    // Generate new session ID using uuid for better uniqueness
    const newSessionId = `session_${uuidv4()}`;
    localStorage.setItem("chat_session_id", newSessionId);
    return newSessionId;
  });

  const [messages, setMessages] = useState<Message[]>([
    {
      id: "1",
      content:
        "Hello! I'm your intelligent home decor assistant. I can help you discover beautiful fabrics, rugs, sofas, curtains, and furniture pieces. What would you like to explore today?",
      sender: "ai",
      timestamp: new Date(),
    },
  ]);
  const [inputValue, setInputValue] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isInputFocused, setIsInputFocused] = useState(false);
  const [isConversationalMode, setIsConversationalMode] = useState(false);

  // New state for product selection management
  const [selectedProducts, setSelectedProducts] = useState<any[]>([]);
  const [currentProductView, setCurrentProductView] = useState<
    "search" | "selection" | "details"
  >("search");

  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  const resetSession = () => {
    const newSessionId = `session_${uuidv4()}`;
    localStorage.setItem("chat_session_id", newSessionId);
    window.location.reload(); // Simple way to reset the session
  };

  // Handle product selection from any component
  const handleProductSelection = useCallback(
    (product: any, selected: boolean) => {
      setSelectedProducts((prev) => {
        if (selected) {
          // Add product if not already selected
          if (!prev.some((p) => p.product_id === product.product_id)) {
            return [...prev, product];
          }
        } else {
          // Remove product if selected
          return prev.filter((p) => p.product_id !== product.product_id);
        }
        return prev;
      });
    },
    []
  );

  // Handle switching between different product views
  const handleProductViewChange = useCallback(
    (view: "search" | "selection" | "details") => {
      setCurrentProductView(view);
    },
    []
  );

  // Clear all selected products
  const handleClearProductSelection = useCallback(() => {
    setSelectedProducts([]);
    setCurrentProductView("search");
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSendMessage = async () => {
    if (!inputValue.trim() || isLoading) return;

    const userMessage: Message = {
      id: Date.now().toString(),
      content: inputValue.trim(),
      sender: "user",
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInputValue("");
    setIsLoading(true);

    try {
      console.log(`[SESSION] Using session ID: ${sessionId}`);
      const endpoint = isConversationalMode
        ? "http://127.0.0.1:8000/api/v1/conversational-chat"
        : "http://127.0.0.1:8000/chat";
      console.log(
        `[MODE] Using ${
          isConversationalMode ? "Conversational" : "Standard"
        } mode`
      );

      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message: userMessage.content,
          session_id: sessionId,
        }),
      });

      if (!response.ok) {
        throw new Error("Failed to get response");
      }

      const data = await response.json();
      console.log("Backend response:", data); // Debug log

      // Parse the response based on the mode and backend structure
      let parsedContent: any;

      // Handle conversational mode response
      if (isConversationalMode) {
        console.log("Processing conversational response");
        parsedContent = {
          response_type: "conversational",
          message: data.message,
          follow_up_questions: data.follow_up_questions || [],
          thinking: data.thinking || "",
          confidence: data.confidence || 0,
          sources_used: data.sources_used || [],
          conversation_context: data.conversation_context || {},
          products: data.products || [],
        };
      }
      // Check if this is the new response contract structure (has response_type)
      else if (data.response_type) {
        console.log(
          "Processing new response contract structure:",
          data.response_type
        );

        // For the new structure, pass the entire response object
        parsedContent = data;
      } else if (data.type && data.response) {
        // Handle legacy structure for backward compatibility
        console.log("Processing legacy structure:", data.type);

        if (
          data.type === "product_suggestion" &&
          typeof data.response === "object"
        ) {
          console.log("Processing product_suggestion");
          parsedContent = data.response as ProductResponseData;
        } else if (
          data.type === "category_not_found" &&
          typeof data.response === "object"
        ) {
          console.log("Processing category_not_found");
          parsedContent = data.response as CategoryNotFoundData;
        } else if (
          data.type === "budget_constraint" &&
          typeof data.response === "object"
        ) {
          console.log("Processing budget_constraint");
          parsedContent = data.response as BudgetConstraintData;
        } else if (
          data.type === "category_list" &&
          typeof data.response === "object" &&
          data.response.categories
        ) {
          console.log("Processing category_list");
          parsedContent = data.response.categories as string[];
        } else if (
          data.type === "clarification" &&
          typeof data.response === "object" &&
          data.response.message
        ) {
          console.log("Processing clarification");
          parsedContent = data.response.message;
        } else if (
          data.type === "greeting" &&
          typeof data.response === "object"
        ) {
          console.log("Processing greeting");
          parsedContent = data.response.message;
        } else if (
          data.type === "text" &&
          typeof data.response === "object" &&
          data.response.message
        ) {
          console.log("Processing text response");
          parsedContent = data.response as any; // Pass the entire object for text responses
        } else if (data.type === "error") {
          // Handle error type from backend
          if (typeof data.response === "object" && data.response.message) {
            parsedContent = data.response.message;
          } else if (typeof data.response === "string") {
            parsedContent = data.response;
          } else {
            parsedContent = "An unknown error occurred.";
          }
        } else {
          console.log("Processing as string response");
          parsedContent = data.response as string;
        }
      } else {
        // Fallback for unknown structure
        console.log("Unknown response structure, processing as string");
        parsedContent = data as string;
      }

      console.log("Final parsed content:", parsedContent);

      const aiMessage: Message = {
        id: (Date.now() + 1).toString(),
        content: parsedContent,
        sender: "ai",
        timestamp: new Date(),
        userQuery:
          (data.response_type === "product_suggestion" ||
            data.response_type === "budget_constraint" ||
            data.type === "product_suggestion" ||
            data.type === "budget_constraint") &&
          typeof userMessage.content === "string"
            ? userMessage.content
            : undefined,
      };

      setMessages((prev) => [...prev, aiMessage]);
    } catch (error) {
      console.error("Error sending message:", error);
      const errorMessage: Message = {
        id: (Date.now() + 1).toString(),
        content:
          "Sorry, I'm having trouble connecting right now. Please try again in a moment.",
        sender: "ai",
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  // Handle category click
  const handleCategoryClick = (category: string) => {
    setInputValue(category);
  };

  // Test function to simulate product response
  const handleTestProductResponse = () => {
    const testProductResponse: ProductResponseData = {
      type: "product_suggestion",
      summary:
        "Here are some beautiful home decor products that match your request:",
      products: [
        {
          name: "Modern Velvet Sofa",
          price: "12999",
          url: "https://example.com/sofa1",
        },
        {
          name: "Persian Area Rug",
          price: "8999",
          url: "https://example.com/rug1",
        },
        {
          name: "Elegant Curtain Set",
          price: "2999",
          url: "https://example.com/curtain1",
        },
        {
          name: "Alison Bed Side Table",
          price: "13498",
          url: "https://example.com/bedside1",
        },
        {
          name: "Marcus Bedside Table",
          price: "3599",
          url: "https://example.com/bedside2",
        },
        {
          name: "Bonin Bedside Table",
          price: "5999",
          url: "https://example.com/bedside3",
        },
        {
          name: "Luxury Fabric Collection",
          price: "2499",
          url: "https://example.com/fabric1",
        },
        {
          name: "Handmade Wool Rug",
          price: "15999",
          url: "https://example.com/rug2",
        },
      ],
    };

    const testMessage: Message = {
      id: Date.now().toString(),
      content: testProductResponse,
      sender: "ai",
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, testMessage]);
  };

  // Test function to simulate category not found response
  const handleTestCategoryNotFound = () => {
    const testCategoryNotFound: CategoryNotFoundData = {
      type: "category_not_found",
      requested_category: "dining chairs",
      available_categories: ["bedside tables", "sofas", "curtains", "rugs"],
      message:
        "We don't have dining chairs in our catalog. Here are our available categories.",
    };

    const testMessage: Message = {
      id: Date.now().toString(),
      content: testCategoryNotFound,
      sender: "ai",
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, testMessage]);
  };

  // Test function to simulate budget constraint response
  const handleTestBudgetConstraint = () => {
    const testBudgetConstraint: BudgetConstraintData = {
      type: "budget_constraint",
      category: "sofas",
      requested_budget: "under 500",
      message: "We found sofas but none under your budget of under 500.",
    };

    const testMessage: Message = {
      id: Date.now().toString(),
      content: testBudgetConstraint,
      sender: "ai",
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, testMessage]);
  };

  // Loading button function to simulate API call with animated border
  const handleLoadingButton = async () => {
    if (isLoading) return;

    setIsLoading(true);

    // Simulate API call delay
    await new Promise((resolve) => setTimeout(resolve, 10000));

    // Add a simple response after loading
    const loadingResponse: Message = {
      id: Date.now().toString(),
      content:
        "This is a simulated response from the loading button. The animated border effect has been tested successfully! 🎉",
      sender: "ai",
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, loadingResponse]);
    setIsLoading(false);
  };

  // Don't render until mounted to prevent hydration mismatch
  if (!mounted) {
    return null;
  }

  return (
    <div
      className={`flex flex-col relative overflow-hidden mobile-full-height ${
        isDark ? "dark" : ""
      }`}
      style={{ height: "calc(100vh - 20px)" }}
    >
      {/* Background Elements */}
      <div className="absolute  pointer-events-none" />

      {/* Header */}
      <motion.header
        initial={{ y: -20, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.6, ease: "easeOut" }}
        className="bg-white/70 dark:bg-gray-800/70 backdrop-blur-xl border-b border-white/20 dark:border-gray-700/20 shadow-sm relative z-10"
      >
        <div className="container mx-auto px-4 py-2 sm:py-3 md:py-4 flex items-center justify-between">
          <div className="flex items-center space-x-2 sm:space-x-3">
            <img
              src={logoImageMain}
              alt="Beautiful Homes Logo"
              width="135"
              height="40"
              className="h-10 w-auto"
            />
          </div>
          <div className="flex items-center space-x-2 sm:space-x-4">
            {/* Conversational Mode Toggle */}
            <motion.button
              onClick={() => setIsConversationalMode(!isConversationalMode)}
              className={`px-3 py-1.5 rounded-full text-xs font-medium transition-all duration-200 ${
                isConversationalMode
                  ? "bg-blue-500 text-white shadow-lg"
                  : "bg-gray-200 dark:bg-gray-700 text-gray-700 dark:text-gray-300 hover:bg-gray-300 dark:hover:bg-gray-600"
              }`}
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
            >
              {isConversationalMode ? "🧠 Conversational" : "🤖 Standard"}
            </motion.button>
            <DarkModeToggle isDark={isDark} onToggle={toggleTheme} />
            <motion.div
              className="hidden sm:flex items-center space-x-2 text-sm text-gray-500 dark:text-gray-400"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.3 }}
            >
              <motion.div
                className="w-2 h-2 bg-green-400 rounded-full shadow-sm"
                animate={{ scale: [1, 1.2, 1] }}
                transition={{ duration: 2, repeat: Infinity }}
              />
              <span className="font-medium">Online</span>
            </motion.div>
          </div>
        </div>
      </motion.header>

      {/* Chat Container */}
      <div className="container mx-auto px-4 sm:px-4 pt-2 sm:pt-4 pb-0 max-w-[1200px] min-w-[375px] flex-1 flex flex-col min-h-0">
        <div className="bg-white dark:bg-gray-900 flex-1 flex flex-col relative overflow-hidden border border-gray-200 dark:border-gray-700 rounded-lg min-h-0">
          {/* Chat container background */}
          <div className="absolute inset-0 bg-gradient-to-b from-white/20 via-white/10 to-white/5 dark:from-gray-800/20 dark:via-gray-800/10 dark:to-gray-800/5 pointer-events-none" />

          {/* Messages Area */}
          <div className="flex-1 overflow-y-auto p-2 sm:p-3 md:p-6 space-y-3 sm:space-y-4 md:space-y-6 relative min-h-0 flex flex-col">
            {/* Welcome Section */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="flex flex-col items-center justify-between pb-4 sm:pb-7"
            >
              <div className="flex flex-col items-start w-full">
                <img
                  src={logoImage}
                  alt="Beautiful Homes Logo"
                  width="60"
                  height="75"
                  className="sm:w-20 sm:h-25"
                />
                <h3 className="text-base sm:text-lg text-left font-semibold mb-2 text-gray-900 dark:text-gray-100 fade-up fade-up-delay-2 font-biorhyme">
                  Welcome to Beautiful Homes AI
                </h3>
                <p className="text-xs sm:text-sm text-left text-gray-600 dark:text-gray-300 fade-up fade-up-delay-3 font-biorhyme">
                  Ask me about home decor, furniture, materials, or get product
                  recommendations!
                </p>
              </div>
            </motion.div>

            <AnimatePresence mode="wait">
              {messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                  onCategoryClick={handleCategoryClick}
                  onProductSelect={handleProductSelection}
                  selectedProducts={selectedProducts}
                  onProductViewChange={handleProductViewChange}
                  onFollowUpClick={(question) => {
                    // Send follow-up question as a new message
                    setInputValue(question);
                    handleSendMessage();
                  }}
                />
              ))}
            </AnimatePresence>

            {isLoading && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.3 }}
                className="flex items-start space-x-3 w-full"
              >
                <motion.div
                  className="w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 shadow-lg"
                  animate={{ scale: [1, 1.1, 1] }}
                  transition={{ duration: 1.5, repeat: Infinity }}
                >
                  <div className="w-10 h-10 rounded-full p-2 flex items-center justify-center flex-shrink-0 shadow-lg">
                    <img
                      src={logoImageAP}
                      alt="Beautiful Homes Logo AP"
                      width="60"
                      height="75"
                      className="sm:w-20 sm:h-25"
                    />
                  </div>
                </motion.div>
                <div className="bg-white/80 dark:bg-gray-800/80 backdrop-blur-sm rounded-2xl px-4 py-3 shadow-lg border border-white/50 dark:border-gray-600/50 max-w-xs lg:max-w-md">
                  <TypingIndicator />
                </div>
              </motion.div>
            )}

            <div ref={messagesEndRef} />
          </div>

          {/* Input Area */}
          <motion.div
            className="p-2 sm:p-3 md:p-4 border-t border-white/30 dark:border-gray-600/30 bg-white/20 dark:bg-gray-800/20 backdrop-blur-sm relative flex-shrink-0 mobile-input-area"
            animate={{
              backgroundColor: isInputFocused
                ? isDark
                  ? "rgba(55, 65, 81, 0.4)"
                  : "rgba(255, 255, 255, 0.4)"
                : isDark
                ? "rgba(55, 65, 81, 0.2)"
                : "rgba(255, 255, 255, 0.2)",
            }}
            transition={{ duration: 0.3 }}
          >
            <div className="flex flex-col space-y-1">
              {/* Integrated Textarea with Button */}
              <div className="flex-1">
                <AnimatedTextarea
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyPress={handleKeyPress}
                  onFocus={() => setIsInputFocused(true)}
                  onBlur={() => setIsInputFocused(false)}
                  placeholder="✨ Tell me about your dream room... What's your style, budget, and vibe?"
                  placeholderMobile="✨ Tell me about your dream room..."
                  isLoading={isLoading}
                  disabled={isLoading}
                  onSend={handleSendMessage}
                  canSend={inputValue.trim().length > 0}
                />
              </div>

              {/* Help text - centered and compact */}
              <div className="text-center">
                <p className="text-xs text-gray-500 dark:text-gray-400 font-medium">
                  Press Enter to send, Shift+Enter for new line
                </p>
              </div>
            </div>
          </motion.div>
        </div>
      </div>
    </div>
  );
}

export default App;
