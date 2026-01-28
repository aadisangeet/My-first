package com.example.helloworldservice;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.test.web.servlet.MockMvc;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

@WebMvcTest(HelloWorldService.HelloWorldController.class)
class HelloWorldServiceTest {

    @Autowired
    private MockMvc mockMvc;

    @Test
    void testSayHelloReturnsCorrectMessage() throws Exception {
        mockMvc.perform(get("/api/hello"))
                .andExpect(status().isOk())
                .andExpect(content().string("Hello, World!"));
    }

    @Test
    void testEndpointReturnsHttp200Status() throws Exception {
        mockMvc.perform(get("/api/hello"))
                .andExpect(status().isOk());
    }

    @Test
    void testEndpointAccessibleAtCorrectPath() throws Exception {
        mockMvc.perform(get("/api/hello"))
                .andExpect(status().isOk())
                .andExpect(content().string("Hello, World!"));
    }

    @Test
    void testResponseBodyIsExactlyHelloWorld() throws Exception {
        mockMvc.perform(get("/api/hello"))
                .andExpect(content().string("Hello, World!"));
    }

    @Test
    void testResponseDoesNotContainDebugStrings() throws Exception {
        String response = mockMvc.perform(get("/api/hello"))
                .andExpect(status().isOk())
                .andReturn()
                .getResponse()
                .getContentAsString();

        org.junit.jupiter.api.Assertions.assertFalse(
                response.toLowerCase().contains("test"),
                "Response should not contain debug/test strings");
        org.junit.jupiter.api.Assertions.assertFalse(
                response.toLowerCase().contains("debug"),
                "Response should not contain debug strings");
        org.junit.jupiter.api.Assertions.assertFalse(
                response.toLowerCase().contains("todo"),
                "Response should not contain TODO strings");
    }
}
