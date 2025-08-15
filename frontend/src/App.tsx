import React, { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Send, Bot } from "lucide-react";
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
  const [messages, setMessages] = useState<Message[]>([
    {
      id: "1",
      content:
        "Hey there! 👋 I'm your home design buddy who's here to help you create the space of your dreams. Whether you're planning a complete makeover or just looking for some inspiration, I've got your back! What's on your mind today?",
      sender: "ai",
      timestamp: new Date(),
    },
  ]);
  const [inputValue, setInputValue] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isInputFocused, setIsInputFocused] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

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
      const response = await fetch("/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message: userMessage.content,
          session_id: "default",
        }),
      });

      if (!response.ok) {
        throw new Error("Failed to get response");
      }

      const data = await response.json();

      // Handle the new response format from backend
      let parsedContent:
        | string
        | ProductResponseData
        | CategoryNotFoundData
        | BudgetConstraintData
        | CategoryListData
        | TextResponseData
        | string[];

      if (
        data.type === "product_suggestion" &&
        typeof data.response === "object"
      ) {
        parsedContent = data.response as ProductResponseData;
      } else if (
        data.type === "category_not_found" &&
        typeof data.response === "object"
      ) {
        parsedContent = data.response as CategoryNotFoundData;
      } else if (
        data.type === "budget_constraint" &&
        typeof data.response === "object"
      ) {
        parsedContent = data.response as BudgetConstraintData;
      } else if (
        data.type === "category_list" &&
        typeof data.response === "object" &&
        data.response.categories
      ) {
        parsedContent = data.response.categories as string[];
      } else if (data.type === "category_list" && data.categories) {
        parsedContent = data.categories as string[];
      } else if (
        data.type === "clarification" &&
        typeof data.response === "object" &&
        data.response.message
      ) {
        parsedContent = data.response.message;
      } else if (
        data.type === "greeting" &&
        typeof data.response === "object"
      ) {
        parsedContent = data.response.message;
      } else if (
        data.type === "text" &&
        typeof data.response === "object" &&
        data.response.message
      ) {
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
        parsedContent = data.response as string;
      }

      const aiMessage: Message = {
        id: (Date.now() + 1).toString(),
        content: parsedContent,
        sender: "ai",
        timestamp: new Date(),
        userQuery:
          (data.type === "product_suggestion" ||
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

  // Handle action click from knowledge blog responses
  const handleActionClick = (action: string) => {
    console.log("Action clicked:", action);
    // You can implement specific actions here, like:
    // - Opening a new chat with the action as context
    // - Navigating to a specific page
    // - Triggering a specific workflow
    setInputValue(action);
  };

  // Handle follow-up question click from knowledge blog responses
  const handleFollowUpClick = (question: string) => {
    console.log("Follow-up question clicked:", question);
    // Set the follow-up question as the new input
    setInputValue(question);
    // Optionally, you can auto-send the question
    // handleSendMessage();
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
      className={`min-h-screen flex flex-col relative overflow-hidden ${
        isDark ? "dark" : ""
      }`}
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
        <div className="container mx-auto px-4 py-3 sm:py-4 flex items-center justify-between">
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
      <div className="container mx-auto px-4 sm:px-4 pt-4 pb-0">
        <div className="bg-white dark:bg-gray-900 h-[500px] sm:h-[600px] flex flex-col relative overflow-hidden border border-gray-200 dark:border-gray-700 rounded-lg">
          {/* Chat container background */}
          <div className="absolute inset-0 bg-gradient-to-b from-white/20 via-white/10 to-white/5 dark:from-gray-800/20 dark:via-gray-800/10 dark:to-gray-800/5 pointer-events-none" />

          {/* Messages Area */}
          <div className="flex-1 overflow-y-auto p-3 sm:p-6 space-y-4 sm:space-y-6 relative min-h-0">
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
                  Let's chat about your dream space! I'm here to share ideas,
                  tips, and inspiration for your home.
                </p>
              </div>
            </motion.div>

            <AnimatePresence mode="wait">
              {messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                  onCategoryClick={handleCategoryClick}
                  onActionClick={handleActionClick}
                  onFollowUpClick={handleFollowUpClick}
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
            className="p-3 sm:p-6 border-t border-white/30 dark:border-gray-600/30 bg-white/20 dark:bg-gray-800/20 backdrop-blur-sm relative"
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
            <div className="flex flex-col sm:flex-row sm:items-center space-y-3 sm:space-y-0 sm:space-x-4">
              <div className="flex-1">
                <AnimatedTextarea
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyPress={handleKeyPress}
                  onFocus={() => setIsInputFocused(true)}
                  onBlur={() => setIsInputFocused(false)}
                  placeholder="✨ What's your dream space like? Tell me about your style, budget, or any specific ideas you have in mind!"
                  isLoading={isLoading}
                  disabled={isLoading}
                />
              </div>
            </div>

            <div className="flex sm:flex-row sm:items-center sm:justify-between space-y-2 sm:space-y-0 justify-between items-center">
              <div className="text-xs text-gray-500 dark:text-gray-400 font-medium">
                Press Enter to send, Shift+Enter for new line
              </div>
              <div className="flex items-center justify-end space-x-2">
                <motion.button
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  onClick={handleSendMessage}
                  disabled={!inputValue.trim() || isLoading}
                  className={`w-10 h-10 sm:w-12 sm:h-12 rounded-xl sm:rounded-2xl flex items-center justify-center transition-all duration-300 shadow-lg ${
                    inputValue.trim() && !isLoading
                      ? "bg-gradient-to-br from-blue-500 to-purple-600 hover:from-blue-600 hover:to-purple-700 text-white shadow-xl hover:shadow-2xl"
                      : "bg-gray-200/80 dark:bg-gray-600/80 text-gray-400 dark:text-gray-500 cursor-not-allowed backdrop-blur-sm"
                  }`}
                >
                  {isLoading ? (
                    <motion.div
                      className="w-4 h-4 sm:w-5 sm:h-5 border-2 border-white border-t-transparent rounded-full"
                      animate={{ rotate: 360 }}
                      transition={{
                        duration: 1,
                        repeat: Infinity,
                        ease: "linear",
                      }}
                    />
                  ) : (
                    <Send className="w-4 h-4 sm:w-5 sm:h-5" />
                  )}
                </motion.button>
              </div>

              {/* <div className="flex flex-wrap gap-2">
                <motion.button
                  onClick={handleLoadingButton}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  disabled={isLoading}
                  className={`text-xs px-2 py-1 sm:px-3 sm:py-1.5 rounded-xl transition-all duration-200 backdrop-blur-sm border font-medium shadow-sm ${
                    isLoading
                      ? "bg-gradient-to-r from-pink-500 to-orange-500 text-white border-pink-400/50 cursor-not-allowed"
                      : "bg-gradient-to-r from-blue-500 to-purple-600 hover:from-blue-600 hover:to-purple-700 text-white border-blue-400/50 hover:shadow-lg"
                  }`}
                >
                  {isLoading ? (
                    <div className="flex items-center space-x-1">
                      <motion.div
                        className="w-3 h-3 border border-white border-t-transparent rounded-full"
                        animate={{ rotate: 360 }}
                        transition={{
                          duration: 1,
                          repeat: Infinity,
                          ease: "linear",
                        }}
                      />
                      <span>Loading...</span>
                    </div>
                  ) : (
                    "Test Loading Effect"
                  )}
                </motion.button>
                <motion.button
                  onClick={handleTestProductResponse}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  className="text-xs bg-white/60 dark:bg-gray-700/60 hover:bg-white/80 dark:hover:bg-gray-700/80 text-gray-600 dark:text-gray-300 px-2 py-1 sm:px-3 sm:py-1.5 rounded-xl transition-all duration-200 backdrop-blur-sm border border-white/50 dark:border-gray-600/50 font-medium shadow-sm"
                >
                  Test Products
                </motion.button>
                <motion.button
                  onClick={handleTestCategoryNotFound}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  className="text-xs bg-white/60 dark:bg-gray-700/60 hover:bg-white/80 dark:hover:bg-gray-700/80 text-gray-600 dark:text-gray-300 px-2 py-1 sm:px-3 sm:py-1.5 rounded-xl transition-all duration-200 backdrop-blur-sm border border-white/50 dark:border-gray-600/50 font-medium shadow-sm"
                >
                  Test Category Not Found
                </motion.button>
                <motion.button
                  onClick={handleTestBudgetConstraint}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  className="text-xs bg-white/60 dark:bg-gray-700/60 hover:bg-white/80 dark:hover:bg-gray-700/80 text-gray-600 dark:text-gray-300 px-2 py-1 sm:px-3 sm:py-1.5 rounded-xl transition-all duration-200 backdrop-blur-sm border border-white/50 dark:border-gray-600/50 font-medium shadow-sm"
                >
                  Test Budget Constraint
                </motion.button>
              </div> */}
            </div>
          </motion.div>
        </div>
      </div>
    </div>
  );
}

export default App;
