import React, { forwardRef, useEffect, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Send } from "lucide-react";

interface AnimatedTextareaProps {
  value: string;
  onChange: (e: React.ChangeEvent<HTMLTextAreaElement>) => void;
  onKeyPress: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void;
  onFocus: () => void;
  onBlur: () => void;
  placeholder: string;
  placeholderMobile?: string;
  isLoading: boolean;
  disabled: boolean;
  onSend?: () => void;
  canSend?: boolean;
}

const AnimatedTextarea = forwardRef<HTMLTextAreaElement, AnimatedTextareaProps>(
  (
    {
      value,
      onChange,
      onKeyPress,
      onFocus,
      onBlur,
      placeholder,
      placeholderMobile,
      isLoading,
      disabled,
      onSend,
      canSend = false,
    },
    ref
  ) => {
    const [isFocused, setIsFocused] = React.useState(false);
    const textareaRef = useRef<HTMLTextAreaElement>(null);
    const [isMobile, setIsMobile] = React.useState(false);

    // Check if device is mobile
    React.useEffect(() => {
      const checkMobile = () => {
        setIsMobile(window.innerWidth <= 768);
      };

      checkMobile();
      window.addEventListener("resize", checkMobile);

      return () => window.removeEventListener("resize", checkMobile);
    }, []);

    // Use mobile placeholder if available and on mobile device
    const currentPlaceholder =
      isMobile && placeholderMobile ? placeholderMobile : placeholder;

    const handleFocus = () => {
      setIsFocused(true);
      onFocus();
    };

    const handleBlur = () => {
      setIsFocused(false);
      onBlur();
    };

    // Auto-resize textarea based on content
    useEffect(() => {
      if (textareaRef.current) {
        textareaRef.current.style.height = "auto";
        const scrollHeight = textareaRef.current.scrollHeight;
        const minHeight = 48; // 48px = 3rem (single line)
        const maxHeight = 120; // 120px = 7.5rem (max 5 lines)

        const newHeight = Math.min(
          Math.max(scrollHeight, minHeight),
          maxHeight
        );
        textareaRef.current.style.height = `${newHeight}px`;
      }
    }, [value]);

    // Set the forwarded ref
    useEffect(() => {
      if (typeof ref === "function") {
        ref(textareaRef.current);
      } else if (ref) {
        ref.current = textareaRef.current;
      }
    }, [ref]);

    return (
      <div className="relative">
        {/* Animated border container */}
        <div className="relative rounded-2xl p-[1px] overflow-hidden">
          {/* Animated gradient border */}
          <motion.div
            className="absolute inset-0 rounded-2xl overflow-hidden"
            animate={{
              background: [
                "conic-gradient(from 0deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4, #feca57, #ff9ff3, #54a0ff, #ff6b6b)",
                "conic-gradient(from 90deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4, #feca57, #ff9ff3, #54a0ff, #ff6b6b)",
                "conic-gradient(from 180deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4, #feca57, #ff9ff3, #54a0ff, #ff6b6b)",
                "conic-gradient(from 270deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4, #feca57, #ff9ff3, #54a0ff, #ff6b6b)",
                "conic-gradient(from 360deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4, #feca57, #ff9ff3, #54a0ff, #ff6b6b)",
              ],
            }}
            transition={{
              duration: 2,
              repeat: Infinity,
              ease: "linear",
            }}
            style={{
              opacity: isLoading ? 1 : 0,
            }}
          />

          {/* Inner container with background */}
          <div className="relative rounded-2xl overflow-hidden border-2 border-gray-300 dark:border-gray-600">
            {/* Background */}
            <div
              className="absolute top-0 left-0 right-0 bottom-0 rounded-2xl pointer-events-none dark:hidden z-0"
              style={{
                background:
                  isFocused || isLoading
                    ? "rgba(255, 255, 255, 0.95)"
                    : "rgba(255, 255, 255, 0.8)",
              }}
            />
            {/* Dark mode background */}
            <div
              className="absolute top-0 left-0 right-0 bottom-0 rounded-2xl pointer-events-none hidden dark:block z-0"
              style={{
                background:
                  isFocused || isLoading
                    ? "rgba(15, 23, 42, 0.95)"
                    : "rgba(15, 23, 42, 0.9)",
              }}
            />

            {/* Inner shadow effect - on top of background */}
            <div
              className="absolute top-0 left-0 right-0 bottom-0 rounded-2xl pointer-events-none z-10"
              style={{
                boxShadow: isLoading
                  ? "inset 0 0 10px rgba(255, 107, 107, 0.3), inset 0 0 20px rgba(78, 205, 196, 0.25), inset 0 0 30px rgba(69, 183, 209, 0.2), inset 0 0 40px rgba(150, 206, 180, 0.15), inset 0 0 50px rgba(254, 202, 87, 0.1), inset 0 0 60px rgba(255, 159, 243, 0.08)"
                  : "none",
              }}
            />

            {/* Textarea with integrated button */}
            <div className="relative">
              <textarea
                ref={textareaRef}
                value={value}
                onChange={onChange}
                onKeyPress={onKeyPress}
                onFocus={handleFocus}
                onBlur={handleBlur}
                placeholder={currentPlaceholder}
                disabled={disabled}
                className={`w-full min-h-[48px] px-4 pr-16 py-3 bg-transparent rounded-2xl resize-none transition-all duration-300 relative z-10 border-0 ${
                  disabled ? "cursor-not-allowed opacity-60" : "cursor-text"
                } ${
                  isLoading
                    ? "text-gray-600 dark:text-gray-400"
                    : "text-gray-800 dark:text-gray-100"
                } placeholder-gray-500 dark:placeholder-gray-400 font-medium text-sm sm:text-base leading-6`}
                style={{
                  fontFamily: "inherit",
                  outline: "none",
                  boxShadow: "none",
                  overflow: "hidden",
                  lineHeight: "24px",
                  paddingTop: "12px",
                  paddingBottom: "12px",
                }}
                rows={1}
              />

              {/* Integrated Send Button */}
              {onSend && (
                <motion.button
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  onClick={onSend}
                  disabled={!canSend || isLoading || disabled}
                  className={`absolute right-2 w-8 h-8 sm:w-9 sm:h-9 rounded-lg flex items-center justify-center transition-all duration-300 shadow-lg z-20 ${
                    canSend && !isLoading && !disabled
                      ? "bg-gradient-to-br from-blue-500 to-purple-600 hover:from-blue-600 hover:to-purple-700 text-white shadow-xl hover:shadow-2xl"
                      : "bg-gray-200/80 dark:bg-gray-600/80 text-gray-400 dark:text-gray-500 cursor-not-allowed backdrop-blur-sm"
                  }`}
                  style={{
                    bottom: "9px",
                  }}
                >
                  {isLoading ? (
                    <motion.div
                      className="w-3 h-3 sm:w-4 sm:h-4 border-2 border-white border-t-transparent rounded-full"
                      animate={{ rotate: 360 }}
                      transition={{
                        duration: 1,
                        repeat: Infinity,
                        ease: "linear",
                      }}
                    />
                  ) : (
                    <Send className="w-3 h-3 sm:w-4 sm:h-4" />
                  )}
                </motion.button>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }
);

AnimatedTextarea.displayName = "AnimatedTextarea";

export default AnimatedTextarea;
